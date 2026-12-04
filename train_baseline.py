"""
train_baseline.py  --  retrain published BIQA baselines on OUR splits, under OUR protocol.

Networks and hyperparameters come from pyiqa (IQA-PyTorch) training configs. The training
loop is ours, so every method follows the same rule as the paper's own model:
  epoch chosen on the VALIDATION split, test split scored ONCE at that epoch.
(pyiqa's own loop tracks the best score on whatever set it validates on; pointing that at
the test split would be best-test selection, so it is not used.)

Run in the baseline environment ($DATA/env_bl). Example:
  python train_baseline.py --method topiq --dataset tid2013 --img_root datasets/tid2013 \
      --split_file splits/tid2013_reference.json --split_idx 0
"""
import argparse, copy, json, math, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import curve_fit
from torch.utils.data import Dataset, DataLoader
from pyiqa.archs import build_network              # pyiqa's own constructor (imports the right module)

LOWER_IS_BETTER = {"csiq"}                       # CSIQ manifest stores DMOS (0 = best)
RESIZE = {"koniq10k": (512, 384)}                # pyiqa recipes train KonIQ at 512x384

# Official pyiqa recipes. iters = the recipe's iteration budget; epochs are derived from it
# per dataset (capped), so small and large datasets get comparable optimisation.
RECIPES = {
    "dbcnn": dict(arch="DBCNN", kw=dict(pretrained=False), crop=384, bs=8,
                  stages=[dict(opt="sgd", lr=1e-3, wd=5e-4, iters=6000, freeze_backbone=True),
                          dict(opt="adam", lr=1e-5, wd=5e-4, iters=6000, freeze_backbone=False)],
                  loss=("mse", None), max_epochs=30),
    "hyperiqa": dict(arch="HyperNet", kw=dict(pretrained=False), crop=224, bs=48,
                     stages=[dict(opt="adamw", lr=2e-4, wd=5e-4, epochs=15, milestones=[5, 10])],
                     loss=("l1", "nin"), max_epochs=15),
    "topiq": dict(arch="CFANet", kw=dict(use_ref=False, pretrained=False, backbone_pretrain=True,
                                         num_crop=1, num_attn_layers=1, crop_size=[384, 384],
                                         semantic_model_name="resnet50", block_pool="weighted_avg"),
                  crop=384, bs=16,
                  stages=[dict(opt="adamw", lr=3e-5, wd=1e-5, iters=20000, cosine=50)],
                  loss=("mse", "nin"), max_epochs=50),
    "clipiqa+": dict(arch="CLIPIQA", kw=dict(model_type="clipiqa+", backbone="RN50", pretrained=False,
                                             pos_embedding=True),
                     crop=384, bs=8,
                     stages=[dict(opt="adam", lr=2e-3, wd=0.0, iters=20000, cosine=50)],
                     loss=("mse", "plcc"), max_epochs=50),
}


# ------------------------------------------------------------------ metrics / losses
def logistic4(x, b1, b2, b3, b4):
    return (b1 - b2) / (1 + np.exp(-(x - b3) / (np.abs(b4) + 1e-8))) + b2

def metrics(pred, y):
    srocc = spearmanr(pred, y).correlation
    try:
        popt, _ = curve_fit(logistic4, pred, y, p0=[y.max(), y.min(), np.mean(pred), np.std(pred) + 1e-3],
                            maxfev=20000)
        plcc = pearsonr(logistic4(pred, *popt), y)[0]
    except Exception:
        plcc = pearsonr(pred, y)[0]
    return float(srocc), float(plcc)

def plcc_loss(p, t):
    p, t = p - p.mean(), t - t.mean()
    return 1 - (p * t).sum() / (p.norm() * t.norm() + 1e-8)

def nin_loss(p, t, P=1, Q=2):                     # Norm-in-Norm (Li et al., ACMMM 2020)
    p, t = p - p.mean(), t - t.mean()
    p = p / (p.norm(p=Q) + 1e-8); t = t / (t.norm(p=Q) + 1e-8)
    return ((p - t).abs() ** P).mean() ** (1 / P)

def total_loss(p, t, spec):
    main, extra = spec
    l = F.mse_loss(p, t) if main == "mse" else F.l1_loss(p, t)
    if extra == "nin":  l = l + nin_loss(p, t)
    if extra == "plcc": l = l + plcc_loss(p, t)
    return l


# ------------------------------------------------------------------ data
def index_images(root, names):
    want, found = set(names), {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f in want:
                assert f not in found, f"duplicate image name {f}"
                found[f] = os.path.join(dp, f)
    missing = want - set(found)
    assert not missing, f"{len(missing)} images not found, e.g. {list(missing)[:3]}"
    return found

class DS(Dataset):
    def __init__(self, names, paths, y, crop, train, resize=None):
        self.n, self.p, self.y, self.crop, self.train, self.resize = names, paths, y, crop, train, resize
    def __len__(self): return len(self.n)
    def __getitem__(self, k):
        img = Image.open(self.p[self.n[k]]).convert("RGB")
        if self.resize: img = img.resize(self.resize, Image.BICUBIC)
        w, h = img.size
        if min(w, h) < self.crop:                  # small images (e.g. PIPAL 288px): upscale short side
            s = self.crop / min(w, h); img = img.resize((math.ceil(w * s), math.ceil(h * s)), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        if self.train:
            _, H, W = x.shape
            i, j = np.random.randint(0, H - self.crop + 1), np.random.randint(0, W - self.crop + 1)
            x = x[:, i:i + self.crop, j:j + self.crop]
            if np.random.rand() < 0.5: x = x.flip(-1)
        return x, torch.tensor(self.y[k], dtype=torch.float32)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(RECIPES))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--split_idx", type=int, required=True)
    ap.add_argument("--manifest_dir", default="manifests")
    ap.add_argument("--out_dir", default="results_bl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_epochs", type=int, default=None, help="override the per-recipe epoch cap (smoke tests)")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    R = RECIPES[a.method]
    split_name = os.path.basename(a.split_file).split(".")[0]
    tag = f"{a.dataset}_{split_name}_s{a.split_idx}_{a.method}"
    os.makedirs(a.out_dir, exist_ok=True)

    # --- split + labels: [0,1] with train min/max, higher = better for every dataset
    sp = json.load(open(a.split_file))[a.split_idx]
    man = pd.read_csv(os.path.join(a.manifest_dir, f"{a.dataset}.csv")).set_index("image")
    names = {p: [str(n) for n in sp[p]] for p in ("train", "val", "test")}
    assert not (set(names["train"]) & set(names["test"])), "train/test overlap"
    lo, hi = man.loc[names["train"], "mos"].min(), man.loc[names["train"], "mos"].max()
    def lab(p):
        v = (man.loc[names[p], "mos"].values - lo) / (hi - lo)
        return (1 - v if a.dataset in LOWER_IS_BETTER else v).astype(np.float32)
    ys = {p: lab(p) for p in names}
    paths = index_images(a.img_root, names["train"] + names["val"] + names["test"])
    rs = RESIZE.get(a.dataset)
    dl = {"train": DataLoader(DS(names["train"], paths, ys["train"], R["crop"], True, rs),
                              batch_size=R["bs"], shuffle=True, num_workers=4, drop_last=True, pin_memory=True)}
    for p in ("val", "test"):
        dl[p] = DataLoader(DS(names[p], paths, ys[p], R["crop"], False, rs), batch_size=8,
                           num_workers=4, pin_memory=True)
    ipe = len(dl["train"])
    print(f"[{tag}] train {len(names['train'])} val {len(names['val'])} test {len(names['test'])} | {ipe} it/epoch",
          flush=True)

    net = build_network(dict(type=R["arch"], **R["kw"])).to(dev)

    def predict(loader):
        net.eval(); out = []
        with torch.no_grad():
            for x, _ in loader:
                out.append(net(x.to(dev)).float().view(-1).cpu().numpy())
        return np.concatenate(out)

    # --- train stage by stage; select on validation; next stage starts from the best state so far
    best_val, best_state, best_ep, curve, ep_global, t_train = -2.0, None, -1, [], 0, 0.0
    torch.cuda.reset_peak_memory_stats()
    for si, S in enumerate(R["stages"]):
        if "freeze_backbone" in S:              # DBCNN: stage 1 trains the head only, stage 2 everything
            if S["freeze_backbone"]:
                for n_, q in net.named_parameters(): q.requires_grad = n_.startswith("fc")
            else:
                if best_state is not None: net.load_state_dict(best_state)
                for q in net.parameters(): q.requires_grad = True
        params = [q for q in net.parameters() if q.requires_grad]
        if S["opt"] == "sgd":   opt = torch.optim.SGD(params, lr=S["lr"], momentum=0.9, weight_decay=S["wd"])
        elif S["opt"] == "adam": opt = torch.optim.Adam(params, lr=S["lr"], weight_decay=S["wd"])
        else:                    opt = torch.optim.AdamW(params, lr=S["lr"], weight_decay=S["wd"])
        cap = a.max_epochs or R["max_epochs"]
        n_ep = S["epochs"] if "epochs" in S else max(1, math.ceil(S["iters"] / ipe))
        n_ep = min(n_ep, cap)
        if "milestones" in S: sched = torch.optim.lr_scheduler.MultiStepLR(opt, S["milestones"], 0.1)
        elif "cosine" in S:   sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=min(S["cosine"], n_ep))
        else:                 sched = None
        for ep in range(n_ep):
            net.train(); t0 = time.time()
            for x, y in dl["train"]:
                x, y = x.to(dev, non_blocking=True), y.to(dev)
                opt.zero_grad()
                loss = total_loss(net(x).float().view(-1), y, R["loss"])
                loss.backward(); opt.step()
            if sched: sched.step()
            t_train += time.time() - t0
            v_sr, v_pl = metrics(predict(dl["val"]), ys["val"])
            curve.append({"stage": si, "epoch": ep, "val_srocc": v_sr, "val_plcc": v_pl})
            print(f"  stage {si} ep {ep}/{n_ep}  val SROCC {v_sr:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            if v_sr > best_val:
                best_val, best_ep = v_sr, ep_global
                best_state = copy.deepcopy(net.state_dict())
            ep_global += 1

    # --- test ONCE with the validation-selected weights
    net.load_state_dict(best_state)
    pred = predict(dl["test"])
    t_sr, t_pl = metrics(pred, ys["test"])
    res = {"tag": tag, **vars(a), "best_epoch": best_ep, "best_val_srocc": best_val,
           "test_srocc": t_sr, "test_plcc": t_pl, "curve": curve,
           "train_minutes": t_train / 60, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
           "trainable_params": sum(q.numel() for q in net.parameters()),
           "test_pred": pred.tolist(), "test_names": names["test"]}
    json.dump(res, open(os.path.join(a.out_dir, f"{tag}.json"), "w"))
    print(f"\n[{tag}] best epoch {best_ep} (val {best_val:.4f}) -> TEST SROCC {t_sr:.4f} PLCC {t_pl:.4f}")


if __name__ == "__main__":
    main()
