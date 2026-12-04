"""
lora_adapt_v3.py  --  revision version (v2 + cross-dataset testing via --xeval).

Changes from lora_adapt.py:
  * reads canonical split files (splits/<dataset>_<mode>.json); no internal splitting
  * epoch selected on VALIDATION; test scored ONCE at that epoch (no best-test peeking)
  * label normalization uses TRAIN statistics only
  * --model siglip : SigLIP-only (old setting)
    --model full   : NSS + SigLIP + CLIP-H (Reviewer 3, comment 1)
  * --frozen       : same pipeline with adapters off -> clean frozen baseline
  * --rank / --targets / --loss / --crops for the ablations
  * logs SROCC, PLCC (logistic), train time, peak GPU memory, inference speed,
    trainable params and adapter size into results/<run>.json

Example (decisive experiment, TID2013 split 0):
  python lora_adapt_v2.py --dataset tid2013 --img_root /kaggle/input/.../tid2013 \
      --split_file splits/tid2013_reference.json --split_idx 0 --model full \
      --nss_cache cache/tid2013_nss.npz --cliph_cache cache/tid2013_cliph.npz
  ... same with --frozen
"""
import argparse, json, os, time, copy
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import curve_fit
from PIL import Image
from transformers import AutoModel, AutoImageProcessor
from peft import LoraConfig, get_peft_model

BACKBONES = {"siglip":  "google/siglip-so400m-patch14-384",      # SigLIP-SO400M, 384px
             "siglip2": "google/siglip2-so400m-patch16-512"}     # SigLIP2-SO400M, 512px
LOWER_IS_BETTER = {"csiq"}          # CSIQ stores DMOS (0 = best); all other manifests: higher = better


# ------------------------------------------------------------------ metrics
def logistic4(x, b1, b2, b3, b4):
    return (b1 - b2) / (1 + np.exp(-(x - b3) / (np.abs(b4) + 1e-8))) + b2

def metrics(pred, y):
    srocc = spearmanr(pred, y).correlation
    try:
        p0 = [y.max(), y.min(), np.mean(pred), np.std(pred) + 1e-3]
        popt, _ = curve_fit(logistic4, pred, y, p0=p0, maxfev=20000)
        plcc = pearsonr(logistic4(pred, *popt), y)[0]
    except Exception:
        plcc = pearsonr(pred, y)[0]
    return float(srocc), float(plcc)


# ------------------------------------------------------------------ loss (paper Eq. 11-14)
def hybrid_loss(pred, y, w_plcc=0.5, w_rank=0.5):
    loss = ((pred - y) ** 2).mean()
    if w_plcc > 0:
        pc, yc = pred - pred.mean(), y - y.mean()
        loss = loss + w_plcc * (1 - (pc * yc).sum() / torch.sqrt((pc ** 2).sum() * (yc ** 2).sum() + 1e-8))
    if w_rank > 0:
        dp = pred[:, None] - pred[None, :]
        dy = y[:, None] - y[None, :]
        mask = dy.abs() > 1e-3
        if mask.any():
            loss = loss + w_rank * nn.functional.softplus(-torch.sign(dy[mask]) * dp[mask]).mean()
    return loss

LOSS_W = {"full": (0.5, 0.5), "mse": (0, 0), "mse_plcc": (0.5, 0), "mse_rank": (0, 0.5)}


# ------------------------------------------------------------------ model parts
def make_head(d_in):
    return nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Dropout(0.3),
                         nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.3),
                         nn.Linear(256, 1))

class FixedPreproc(nn.Module):
    """Standardize (+ optional PCA whitening) fit on TRAIN rows only; no gradients."""
    def __init__(self, X_train, n_pca=None, whiten=True):
        super().__init__()
        mu, sd = X_train.mean(0), X_train.std(0) + 1e-8
        W = np.eye(X_train.shape[1], dtype=np.float32)
        if n_pca:
            Z = (X_train - mu) / sd
            U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
            var = (S ** 2) / (len(Z) - 1)
            W = (Vt[:n_pca].T / (np.sqrt(var[:n_pca] + 1e-8) if whiten else 1.0)).astype(np.float32)
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.register_buffer("W", torch.tensor(W))
    def forward(self, x):
        return ((x - self.mu) / self.sd) @ self.W


# ------------------------------------------------------------------ data
def index_images(root, names):
    want, found = set(names), {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f in want:
                assert f not in found, f"duplicate image name {f} under {root}"
                found[f] = os.path.join(dp, f)
    missing = want - set(found)
    assert not missing, f"{len(missing)} images not found, e.g. {list(missing)[:3]}"
    return found

def five_crops(img, frac=0.85):
    W, H = img.size; s = int(frac * min(W, H))
    boxes = [((W - s) // 2, (H - s) // 2), (0, 0), (W - s, 0), (0, H - s), (W - s, H - s)]
    return [img.crop((x, y, x + s, y + s)) for x, y in boxes]

class DS(Dataset):
    def __init__(self, names, paths, y, processor, crops, extra=None):
        self.names, self.paths, self.y, self.p, self.crops, self.extra = names, paths, y, processor, crops, extra
    def __len__(self): return len(self.names)
    def __getitem__(self, k):
        img = Image.open(self.paths[self.names[k]]).convert("RGB")
        ims = five_crops(img) if self.crops == 5 else [img]
        px = self.p(images=ims, return_tensors="pt")["pixel_values"]          # (C,3,H,W)
        ex = torch.tensor(self.extra[k]) if self.extra is not None else torch.zeros(0)
        return px, ex, torch.tensor(self.y[k], dtype=torch.float32)

def load_cache(path, names):
    d = np.load(path, allow_pickle=True)
    lut = {str(n): i for i, n in enumerate(d["names"])}
    miss = [n for n in names if n not in lut]
    assert not miss, f"{path}: {len(miss)} names missing, e.g. {miss[:3]}"
    return d["feats"][[lut[n] for n in names]].astype(np.float32)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--manifest_dir", default="manifests")
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--split_idx", type=int, required=True)
    ap.add_argument("--model", choices=["siglip", "full"], default="full")
    ap.add_argument("--frozen", action="store_true", help="adapters off (frozen baseline)")
    ap.add_argument("--nss_cache"); ap.add_argument("--cliph_cache")
    ap.add_argument("--streams", default="nss,cliph", help="extra frozen streams for --model full: any of nss,cliph")
    ap.add_argument("--no_whiten", action="store_true", help="CLIP-H: plain PCA-256 instead of whitened")
    ap.add_argument("--siglip_cache", help="frozen SigLIP embeddings; with --frozen, skips the backbone entirely")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--targets", default="q_proj,v_proj")
    ap.add_argument("--loss", choices=list(LOSS_W), default="full")
    ap.add_argument("--crops", type=int, choices=[1, 5], default=1)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--backbone", choices=list(BACKBONES), default="siglip")
    ap.add_argument("--select", choices=["val", "last"], default="val")
    ap.add_argument("--xeval", default="", help="comma-separated TARGET datasets: score all their images with the selected model")
    ap.add_argument("--xeval_root", default="datasets", help="folder that holds <dataset>/ image folders")
    ap.add_argument("--fp32", action="store_true", help="disable fp16 autocast (use on GTX 1080Ti)")
    ap.add_argument("--full_ft", action="store_true", help="full fine-tuning: all backbone params trainable, no LoRA")
    ap.add_argument("--peft", choices=["lora", "dora", "adalora"], default="lora",
                    help="PEFT method; same trainer, selection and splits for all three")
    ap.add_argument("--adalora_init_r", type=int, default=12,
                    help="AdaLoRA starting rank, pruned down to --rank (submitted setting: 12 -> 8)")
    ap.add_argument("--bb_lr", type=float, default=None, help="backbone LR (default 1e-4 LoRA, 1e-5 full fine-tuning)")
    a = ap.parse_args()

    CKPT = BACKBONES[a.backbone]
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tg = a.targets.replace(",", "")
    tag = (f"{a.dataset}_{os.path.basename(a.split_file).split('.')[0]}_s{a.split_idx}_{a.model}_"
           f"{'frozen' if a.frozen else ('fullft' if a.full_ft else f'{a.peft}-r{a.rank}-{tg}')}_"
           f"{a.loss}_c{a.crops}" + ("_last" if a.select == "last" else "")
           + ("" if a.model != "full" or a.streams == "nss,cliph" else "_str-" + a.streams.replace(",", "+"))
           + ("_nowhiten" if a.no_whiten else "") + ("_x" if a.xeval else "")
           + ("" if a.backbone == "siglip" else "_" + a.backbone))
    os.makedirs(a.out_dir, exist_ok=True)

    # --- split + labels (train-only normalization)
    sp = json.load(open(a.split_file))[a.split_idx]
    man = pd.read_csv(os.path.join(a.manifest_dir, f"{a.dataset}.csv")).set_index("image")
    names = {p: sp[p] for p in ("train", "val", "test")}
    assert not (set(names["train"]) & set(names["test"])), "train/test overlap"
    mu, sd = man.loc[names["train"], "mos"].mean(), man.loc[names["train"], "mos"].std()
    ys = {p: ((man.loc[names[p], "mos"].values - mu) / sd).astype(np.float32) for p in names}
    paths = None if (a.frozen and a.siglip_cache) else \
        index_images(a.img_root, names["train"] + names["val"] + names["test"])
    print(f"[{tag}] train {len(names['train'])} val {len(names['val'])} test {len(names['test'])}")

    # --- frozen streams (full model)
    extra, pre_extra = {p: None for p in names}, None
    if a.model == "full":
        streams = [x for x in a.streams.split(",") if x]
        parts = {p: [] for p in names}
        if "nss" in streams:
            nss = {p: load_cache(a.nss_cache, names[p]) for p in names}
            pre_nss = FixedPreproc(nss["train"])
            for p in names: parts[p].append(pre_nss(torch.tensor(nss[p])).numpy())
        if "cliph" in streams:
            clh = {p: load_cache(a.cliph_cache, names[p]) for p in names}
            pre_clh = FixedPreproc(clh["train"], n_pca=256, whiten=not a.no_whiten)
            for p in names: parts[p].append(pre_clh(torch.tensor(clh[p])).numpy())
        for p in names:
            extra[p] = np.concatenate(parts[p], 1) if parts[p] else np.zeros((len(names[p]), 0), np.float32)
        d_extra = extra["train"].shape[1]                                   # 138 + 256
    else:
        d_extra = 0

    cached = a.frozen and a.siglip_cache is not None
    if cached:
        from torch.utils.data import TensorDataset
        sigf = {p: load_cache(a.siglip_cache, names[p]) for p in names}
        ex0 = {p: (extra[p] if extra[p] is not None else np.zeros((len(names[p]), 0), np.float32)) for p in names}
        dl = {p: DataLoader(TensorDataset(torch.tensor(sigf[p]), torch.tensor(ex0[p]), torch.tensor(ys[p])),
                            batch_size=128, shuffle=(p == "train")) for p in names}
        sig = nn.Identity()
    else:
        proc = AutoImageProcessor.from_pretrained(CKPT)
        dl = {p: DataLoader(DS(names[p], paths, ys[p], proc, a.crops, extra[p]),
                            batch_size=a.batch_size if p == "train" else 2 * a.batch_size,
                            shuffle=(p == "train"), num_workers=2, pin_memory=True)
              for p in names}
        _full = AutoModel.from_pretrained(CKPT)
        sig = (_full.vision_model if hasattr(_full, "vision_model") else _full).to(dev)
        if a.frozen:
            for q in sig.parameters(): q.requires_grad = False
        else:
            _gc = {"use_reentrant": False}
            (sig if hasattr(sig, "gradient_checkpointing_enable") else _full).gradient_checkpointing_enable(gradient_checkpointing_kwargs=_gc)
            if not a.full_ft:
                tm = a.targets.split(",")
                if a.peft == "adalora":
                    from peft import AdaLoraConfig
                    # The rank schedule is expressed in STEPS, so it must be scaled to the
                    # dataset. With library defaults (tinit=200, tfinal=1000) a small dataset
                    # never finishes pruning and AdaLoRA degenerates into fixed-rank LoRA.
                    # Warmup 12% of steps, pruning complete by 65%. Same as the submitted code.
                    total_step = max(1, a.epochs * max(1, len(dl["train"])))
                    tinit = max(10, int(0.12 * total_step))
                    tfinal = max(tinit + 20, int(0.65 * total_step))
                    deltaT = max(1, (tfinal - tinit) // 100)
                    print(f"    [adalora] init_r={a.adalora_init_r} target_r={a.rank} "
                          f"total_step={total_step} tinit={tinit} tfinal={tfinal} deltaT={deltaT}",
                          flush=True)
                    cfg = AdaLoraConfig(init_r=a.adalora_init_r, target_r=a.rank,
                                        tinit=tinit, tfinal=tfinal, deltaT=deltaT,
                                        lora_alpha=2 * a.rank, target_modules=tm,
                                        lora_dropout=0.05, bias="none", total_step=total_step)
                else:
                    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=tm,
                                     lora_dropout=0.05, bias="none",
                                     **({"use_dora": True} if a.peft == "dora" else {}))
                sig = get_peft_model(sig, cfg)
    # backbone projection: D -> 256 (learned, replaces fixed PCA because the embedding changes)
    D = int(sigf["train"].shape[1]) if cached else int(sig.config.hidden_size)
    sig_proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256)).to(dev) if a.model == "full" else nn.Identity()
    head = make_head((256 + d_extra) if a.model == "full" else D).to(dev)

    lora_params = [q for q in sig.parameters() if q.requires_grad]
    head_params = list(sig_proj.parameters()) + list(head.parameters())
    n_lora, n_head = sum(q.numel() for q in lora_params), sum(q.numel() for q in head_params)
    n_backbone = sum(q.numel() for q in sig.parameters())
    groups = [{"params": head_params, "lr": 5e-4}]
    _bb_lr = a.bb_lr if a.bb_lr is not None else (1e-5 if a.full_ft else 1e-4)
    if lora_params: groups.append({"params": lora_params, "lr": _bb_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    use_amp = (dev == "cuda") and not a.fp32
    scaler = torch.amp.GradScaler(dev, enabled=use_amp)
    w_plcc, w_rank = LOSS_W[a.loss]

    def forward(px, ex):
        if cached:
            f = px.float()
            if a.model == "full":
                f = torch.cat([sig_proj(f), ex.float()], 1)
            return head(f).squeeze(-1)
        B, C = px.shape[:2]
        f = sig(pixel_values=px.flatten(0, 1)).pooler_output.float()
        f = f.view(B, C, -1)
        f = (f / f.norm(dim=-1, keepdim=True)).mean(1)                       # paper Eq. 5
        if a.model == "full":
            f = torch.cat([sig_proj(f), ex.float()], 1)
        return head(f).squeeze(-1)

    def predict(loader):
        sig.eval(); head.eval(); sig_proj.eval(); out = []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=use_amp):
            for px, ex, _ in loader:
                out.append(forward(px.to(dev), ex.to(dev)).float().cpu().numpy())
        return np.concatenate(out)

    # --- train, select on validation
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    best_val, best_ep, best_state, curve, ep_times = -2, -1, None, [], []
    for ep in range(a.epochs):
        sig.train(); head.train(); sig_proj.train(); t0 = time.time()
        for px, ex, yb in dl["train"]:
            px, ex, yb = px.to(dev), ex.to(dev), yb.to(dev)
            opt.zero_grad()
            with torch.autocast(dev, dtype=torch.float16, enabled=use_amp):
                loss = hybrid_loss(forward(px, ex).float(), yb, w_plcc, w_rank)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            scaler.step(opt); scaler.update()
        ep_times.append(time.time() - t0)
        v_sr, v_pl = metrics(predict(dl["val"]), ys["val"])
        curve.append({"epoch": ep, "val_srocc": v_sr, "val_plcc": v_pl, "sec": ep_times[-1]})
        print(f"  ep {ep}  val SROCC {v_sr:.4f}  ({ep_times[-1]:.0f}s)", flush=True)
        if v_sr > best_val or a.select == "last":
            best_val, best_ep = v_sr, ep
            best_state = {"sig": {k: v.detach().clone() for k, v in sig.state_dict().items() if "lora" in k},
                          "proj": copy.deepcopy(sig_proj.state_dict()),
                          "head": copy.deepcopy(head.state_dict())}
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0

    # --- test ONCE at the validation-selected epoch
    if best_state["sig"] and not cached: sig.load_state_dict(best_state["sig"], strict=False)
    sig_proj.load_state_dict(best_state["proj"]); head.load_state_dict(best_state["head"])
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.time(); pred = predict(dl["test"])
    if dev == "cuda": torch.cuda.synchronize()
    ips = len(pred) / (time.time() - t0)
    t_sr, t_pl = metrics(pred, ys["test"])

    # --- cross-dataset: score EVERY image of each target dataset with the validation-selected model
    xres = {}
    for T in [t for t in a.xeval.split(",") if t]:
        mT = pd.read_csv(os.path.join(a.manifest_dir, f"{T}.csv"))
        nT = mT.image.astype(str).tolist()
        sign = 1.0 if (T in LOWER_IS_BETTER) == (a.dataset in LOWER_IS_BETTER) else -1.0
        yT = (sign * mT.mos.values).astype(np.float32)
        exT = None
        if a.model == "full":
            pT = []
            if "nss" in streams:
                pT.append(pre_nss(torch.tensor(load_cache(os.path.join(os.path.dirname(a.nss_cache), f"{T}_nss.npz"), nT))).numpy())
            if "cliph" in streams:
                pT.append(pre_clh(torch.tensor(load_cache(os.path.join(os.path.dirname(a.cliph_cache), f"{T}_cliph.npz"), nT))).numpy())
            exT = np.concatenate(pT, 1) if pT else np.zeros((len(nT), 0), np.float32)
        if cached:
            sT = load_cache(os.path.join(os.path.dirname(a.siglip_cache), f"{T}_siglip.npz"), nT)
            e0 = exT if exT is not None else np.zeros((len(nT), 0), np.float32)
            ldT = DataLoader(TensorDataset(torch.tensor(sT), torch.tensor(e0), torch.tensor(yT)), batch_size=128)
        else:
            pthT = index_images(os.path.join(a.xeval_root, T), nT)
            ldT = DataLoader(DS(nT, pthT, yT, proc, a.crops, exT), batch_size=2 * a.batch_size,
                             num_workers=2, pin_memory=True)
        x_sr, x_pl = metrics(predict(ldT), yT)
        xres[T] = {"srocc": x_sr, "plcc": x_pl, "n": len(nT)}
        print(f"  cross-dataset {a.dataset} -> {T}: SROCC {x_sr:.4f} PLCC {x_pl:.4f} (n={len(nT)})", flush=True)

    adapter_mb = 0.0
    if not a.frozen and not a.full_ft and not cached:
        tmp = f"/tmp/{tag}_adapter"; sig.save_pretrained(tmp)
        adapter_mb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(tmp) for f in fs) / 2**20

    res = {"tag": tag, **vars(a), "best_epoch": best_ep, "best_val_srocc": best_val,
           "test_srocc": t_sr, "test_plcc": t_pl, "curve": curve,
           "efficiency": {"sec_per_epoch": float(np.mean(ep_times)), "peak_gpu_gb": peak_mem,
                          "test_images_per_sec": ips, "trainable_lora": n_lora,
                          "trainable_head": n_head, "backbone_params": n_backbone,
                          "lora_fraction_pct": 100 * n_lora / max(n_backbone, 1), "adapter_mb": adapter_mb},
           "test_pred": pred.tolist(), "test_names": names["test"], "xeval": xres}
    json.dump(res, open(os.path.join(a.out_dir, f"{tag}.json"), "w"))
    print(f"\n[{tag}] best epoch {best_ep} (val {best_val:.4f}) -> TEST SROCC {t_sr:.4f} PLCC {t_pl:.4f} | "
          f"{np.mean(ep_times):.0f}s/ep, {peak_mem:.1f} GB, {ips:.1f} img/s")


if __name__ == "__main__":
    main()
