#!/usr/bin/env python
"""StairIQA (Sun et al., JSTSP 2023) retrained on OUR splits, under OUR protocol.

Reviewer 1 asked for StairIQA. The authors release code but not a protocol that matches
ours, so the network, loss, optimiser and input pipeline are theirs, while the splits,
the label normalisation and the epoch selection are the same as for every other baseline:
epoch chosen on the VALIDATION split, test split scored ONCE at that epoch.

Faithful to their train_single_database.py: short side resized to 384, random 320 crop,
batch 30, Adam at 5e-5, StepLR gamma 0.9 every 10 epochs, 100 epochs, five-crop at test,
and their L1RankLoss.

One documented deviation. Their L1RankLoss hardness threshold is expressed in MOS units
(default 1). Our labels are scaled to [0, 1] for all methods, so a threshold of 1 would
mark every pair as hard and change the loss. We use 0.25, which is one unit on a
five-point MOS scale. Override with --hard_thred.

  python train_stairiqa.py --dataset koniq10k --img_root datasets/koniq10k \
      --split_file splits/koniq10k_reference.json --split_idx 0
"""
import argparse, copy, json, math, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import curve_fit
from torch.utils.data import Dataset, DataLoader

LOWER_IS_BETTER = {"csiq"}            # CSIQ manifest stores DMOS (0 = best)
RESIZE_SHORT, CROP = 384, 320         # their --resize / --crop_size


# ---------------------------------------------------------------- their loss
class L1RankLoss(torch.nn.Module):
    """Verbatim from StairIQA/utils.py, with the threshold exposed."""
    def __init__(self, l1_w=1.0, rank_w=1.0, hard_thred=1.0, use_margin=False):
        super().__init__()
        self.l1_w, self.rank_w = l1_w, rank_w
        self.hard_thred, self.use_margin = hard_thred, use_margin

    def forward(self, preds, gts):
        preds, gts = preds.view(-1), gts.view(-1)
        l1 = F.l1_loss(preds, gts) * self.l1_w
        n = len(preds)
        preds = preds.unsqueeze(0).repeat(n, 1); preds_t = preds.t()
        lab = gts.unsqueeze(0).repeat(n, 1); lab_t = lab.t()
        masks = torch.sign(lab - lab_t)
        hard = (torch.abs(lab - lab_t) < self.hard_thred) & (torch.abs(lab - lab_t) > 0)
        if self.use_margin:
            rank = hard * torch.relu(torch.abs(lab - lab_t) - masks * (preds - preds_t))
        else:
            rank = hard * torch.relu(-masks * (preds - preds_t))
        return l1 + (rank.sum() / (hard.sum() + 1e-8)) * self.rank_w


# ---------------------------------------------------------------- metrics
def logistic4(x, b1, b2, b3, b4):
    return (b1 - b2) / (1 + np.exp(-(x - b3) / (np.abs(b4) + 1e-8))) + b2

def metrics(pred, y):
    srocc = spearmanr(pred, y).correlation
    try:
        popt, _ = curve_fit(logistic4, pred, y,
                            p0=[y.max(), y.min(), np.mean(pred), np.std(pred) + 1e-3], maxfev=20000)
        plcc = pearsonr(logistic4(pred, *popt), y)[0]
    except Exception:
        plcc = pearsonr(pred, y)[0]
    return float(srocc), float(plcc)


# ---------------------------------------------------------------- data
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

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

def _to_tensor(img):
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - MEAN) / STD

class DS(Dataset):
    """train: short side -> 384, random 320 crop, hflip.
    eval: short side -> 384, five 320 crops (their --test_method five)."""
    def __init__(self, names, paths, y, train):
        self.n, self.p, self.y, self.train = names, paths, y, train
    def __len__(self): return len(self.n)
    def __getitem__(self, k):
        img = Image.open(self.p[self.n[k]]).convert("RGB")
        w, h = img.size
        s = RESIZE_SHORT / min(w, h)
        if abs(s - 1.0) > 1e-6:
            img = img.resize((max(CROP, math.ceil(w * s)), max(CROP, math.ceil(h * s))), Image.BICUBIC)
        w, h = img.size
        y = torch.tensor(self.y[k], dtype=torch.float32)
        if self.train:
            i = np.random.randint(0, h - CROP + 1); j = np.random.randint(0, w - CROP + 1)
            x = _to_tensor(img.crop((j, i, j + CROP, i + CROP)))
            if np.random.rand() < 0.5: x = x.flip(-1)
            return x, y
        boxes = [(0, 0, CROP, CROP), (w - CROP, 0, w, CROP), (0, h - CROP, CROP, h),
                 (w - CROP, h - CROP, w, h),
                 ((w - CROP) // 2, (h - CROP) // 2, (w - CROP) // 2 + CROP, (h - CROP) // 2 + CROP)]
        return torch.stack([_to_tensor(img.crop(b)) for b in boxes]), y


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--split_idx", type=int, required=True)
    ap.add_argument("--manifest_dir", default="manifests")
    ap.add_argument("--out_dir", default="results_bl")
    ap.add_argument("--repo", default="/gdata1/bishr/StairIQA")
    ap.add_argument("--epochs", type=int, default=100)      # their --num_epochs
    ap.add_argument("--batch_size", type=int, default=30)   # their --batch_size
    ap.add_argument("--lr", type=float, default=5e-5)       # their --lr
    ap.add_argument("--decay_ratio", type=float, default=0.9)
    ap.add_argument("--decay_interval", type=int, default=10)
    ap.add_argument("--hard_thred", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    assert torch.cuda.is_available(), "no GPU visible: refusing to run on CPU"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    sys.path.insert(0, a.repo)
    from models.stairIQA_resnet import resnet50 as StairIQA   # noqa: E402

    split_name = os.path.basename(a.split_file).split(".")[0]
    tag = f"{a.dataset}_{split_name}_s{a.split_idx}_stairiqa"
    os.makedirs(a.out_dir, exist_ok=True)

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

    dl = {"train": DataLoader(DS(names["train"], paths, ys["train"], True),
                              batch_size=a.batch_size, shuffle=True, num_workers=4,
                              drop_last=True, pin_memory=True)}
    for p in ("val", "test"):                      # batch 1: five crops per item, sizes vary
        dl[p] = DataLoader(DS(names[p], paths, ys[p], False), batch_size=1,
                           num_workers=4, pin_memory=True)
    print(f"[{tag}] train {len(names['train'])} val {len(names['val'])} test {len(names['test'])} "
          f"| {len(dl['train'])} it/epoch", flush=True)

    net = StairIQA(pretrained=True).to(dev)
    crit = L1RankLoss(hard_thred=a.hard_thred)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.decay_interval, gamma=a.decay_ratio)

    def predict(loader):
        net.eval(); out = []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(dev).flatten(0, 1)                 # (1, 5, C, H, W) -> (5, C, H, W)
                out.append(float(net(x).float().view(-1).mean()))   # average the five crops
        return np.asarray(out)

    best_val, best_state, best_ep, curve, t_train = -2.0, None, -1, [], 0.0
    torch.cuda.reset_peak_memory_stats()
    for ep in range(a.epochs):
        net.train(); t0 = time.time()
        for x, y in dl["train"]:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            opt.zero_grad()
            loss = crit(net(x).float().view(-1), y)
            loss.backward(); opt.step()
        sched.step()
        t_train += time.time() - t0
        v_sr, v_pl = metrics(predict(dl["val"]), ys["val"])
        curve.append({"epoch": ep, "val_srocc": v_sr, "val_plcc": v_pl})
        print(f"  ep {ep}/{a.epochs}  val SROCC {v_sr:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if v_sr > best_val:
            best_val, best_ep = v_sr, ep
            best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    pred = predict(dl["test"])
    t_sr, t_pl = metrics(pred, ys["test"])
    res = {"tag": tag, "method": "stairiqa", **vars(a), "best_epoch": best_ep,
           "best_val_srocc": best_val, "test_srocc": t_sr, "test_plcc": t_pl, "curve": curve,
           "train_minutes": t_train / 60,
           "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
           "trainable_params": sum(q.numel() for q in net.parameters()),
           "test_pred": pred.tolist(), "test_names": names["test"]}
    json.dump(res, open(os.path.join(a.out_dir, f"{tag}.json"), "w"))
    print(f"\n[{tag}] best epoch {best_ep} (val {best_val:.4f}) -> "
          f"TEST SROCC {t_sr:.4f} PLCC {t_pl:.4f}")


if __name__ == "__main__":
    main()
