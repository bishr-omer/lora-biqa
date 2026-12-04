#!/usr/bin/env python
"""Training-free NR-IQA metrics (BRISQUE, NIQE, IL-NIQE, PIQE) scored once per image.

These metrics are never trained, so their score for an image does not depend on the
split. They therefore act as a control: any protocol inflation they show is zero by
construction, which isolates content-overlap-driven training as the cause of the
inflation seen in the trained methods.

  python eval_nrfree.py --dataset tid2013 --img_root datasets/tid2013 --method brisque
writes nrfree/<dataset>_<method>.npz with (names, scores).
"""
import argparse, os, json
import numpy as np
import pandas as pd
import torch
from PIL import Image

LOWER_IS_BETTER_METRIC = {"brisque", "niqe", "ilniqe", "piqe"}   # high score = low quality

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--manifest_dir", default="manifests")
    ap.add_argument("--method", required=True)
    ap.add_argument("--out_dir", default="nrfree")
    ap.add_argument("--limit", type=int, default=0, help="debug: score only the first N images")
    a = ap.parse_args()

    import pyiqa
    os.makedirs(a.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    metric = pyiqa.create_metric(a.method, device=dev)

    man = pd.read_csv(os.path.join(a.manifest_dir, f"{a.dataset}.csv"))
    names = list(man["image"])
    if a.limit:
        names = names[:a.limit]

    # index files once (datasets have nested folders)
    want, found = set(names), {}
    for dp, _, fs in os.walk(a.img_root):
        for f in fs:
            if f in want and f not in found:
                found[f] = os.path.join(dp, f)
    miss = [n for n in names if n not in found]
    if miss:
        raise SystemExit(f"{len(miss)} images not found under {a.img_root}, e.g. {miss[:3]}")

    scores = np.full(len(names), np.nan, np.float64)
    for i, n in enumerate(names):
        try:
            with torch.no_grad():
                scores[i] = float(metric(found[n]))
        except Exception as e:                      # IL-NIQE fails on very small images
            print(f"  skip {n}: {e}", flush=True)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(names)}", flush=True)

    np.savez(os.path.join(a.out_dir, f"{a.dataset}_{a.method}.npz"),
             names=np.array(names), scores=scores)
    ok = int(np.isfinite(scores).sum())
    print(f"[{a.dataset}/{a.method}] scored {ok}/{len(names)} images -> "
          f"{a.out_dir}/{a.dataset}_{a.method}.npz")

if __name__ == "__main__":
    main()
