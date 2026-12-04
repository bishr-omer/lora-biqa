#!/usr/bin/env python
"""Per-fold SROCC for the training-free metrics, under both split protocols.
Demonstrates the control: identical scores, so no protocol inflation."""
import glob, json, os, re
import numpy as np
import pandas as pd
from scipy import stats

DSETS = ["tid2013", "csiq", "kadid10k", "pipal", "liveitw", "koniq10k"]
LOWER_IS_BETTER_LABEL = {"csiq"}        # manifest stores DMOS
LOWER_IS_BETTER_METRIC = {"brisque", "niqe", "ilniqe", "piqe"}

def folds(dataset, proto):
    p = f"splits/{dataset}_{proto}.json"
    return json.load(open(p)) if os.path.exists(p) else None

def main():
    files = sorted(glob.glob("nrfree/*_*.npz"))
    if not files:
        print("no nrfree/*.npz yet")
        return
    cells = {}
    for f in files:
        b = os.path.basename(f)[:-4]
        for d in sorted(DSETS, key=len, reverse=True):
            if b.startswith(d + "_"):
                ds, me = d, b[len(d) + 1:]
                break
        else:
            continue
        z = np.load(f, allow_pickle=True)
        s = dict(zip([str(x) for x in z["names"]], z["scores"]))
        man = pd.read_csv(f"manifests/{ds}.csv").set_index("image")["mos"]
        sign_m = -1.0 if me in LOWER_IS_BETTER_METRIC else 1.0
        sign_l = -1.0 if ds in LOWER_IS_BETTER_LABEL else 1.0
        for proto in ("reference", "image"):
            sp = folds(ds, proto)
            if sp is None:
                continue
            vals = []
            for fold in sp:
                t = [n for n in fold["test"] if np.isfinite(s.get(n, np.nan))]
                if len(t) < 20:
                    continue
                x = sign_m * np.array([s[n] for n in t])
                y = sign_l * man.loc[t].values
                vals.append(stats.spearmanr(x, y).correlation)
            if vals:
                cells[(ds, proto, me)] = np.array(vals)
    mets = sorted({k[2] for k in cells})
    ds_all = [d for d in DSETS if any(k[0] == d for k in cells)]
    for proto in ("reference", "image"):
        print(f"\n=== {proto.upper()}-LEVEL test-fold SROCC, training-free metrics ===")
        print(f"{'metric':<10}" + "".join(f"{d:>22}" for d in ds_all))
        for me in mets:
            row = []
            for d in ds_all:
                v = cells.get((d, proto, me))
                row.append("--" if v is None else
                           f"{v.mean():.3f}+-{v.std(ddof=1) if len(v) > 1 else 0:.3f} ({len(v)})")
            print(f"{me:<10}" + "".join(f"{x:>22}" for x in row))
    print("\n=== CONTROL: protocol inflation for training-free metrics (image minus reference) ===")
    print("Expected near zero: these metrics are not trained, so content overlap cannot help them.")
    print(f"{'metric':<10}" + "".join(f"{d:>14}" for d in ds_all))
    for me in mets:
        row = []
        for d in ds_all:
            i, r = cells.get((d, "image", me)), cells.get((d, "reference", me))
            row.append("--" if i is None or r is None else f"{i.mean() - r.mean():+.3f}")
        print(f"{me:<10}" + "".join(f"{x:>14}" for x in row))

if __name__ == "__main__":
    main()
