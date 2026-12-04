#!/usr/bin/env python
"""Zero-shot OneAlign against the adapted model on identical reference-level folds.

Fix over the previous version: the glob "..._siglip_lora-*_full_c1.json" matched the
rank and target-module ablations as well as the main configuration, and because the
results were keyed by split_idx the last file read overwrote the main result on
KADID-10k and KonIQ-10k (giving 0.932 and 0.948 instead of 0.926 and 0.950). The
configuration is now pinned by filename and re-checked against the fields in each file.

Also reports the Nadeau-Bengio corrected resampled test, for consistency with the
rest of the paper's statistics.
"""
import json, glob, os
import numpy as np
import pandas as pd
from scipy import stats

LOWER_IS_BETTER = {"csiq"}
SEEN = {"koniq10k", "kadid10k"}          # present in OneAlign's training data
N = {"tid2013": 10, "csiq": 10, "kadid10k": 5, "pipal": 5, "liveitw": 5, "koniq10k": 5}
MAIN = "siglip_lora-r8-q_projv_proj_full_c1"      # the main configuration, exactly

def nb_ttest(d, K):
    d = np.asarray(d, float); n = len(d)
    v = d.var(ddof=1)
    if n < 2 or v <= 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt((1.0 / n + 1.0 / max(1, K - 2)) * v)
    return t, 2 * stats.t.sf(abs(t), df=n - 1)

print("Zero-shot OneAlign vs LoRA SigLIP on the SAME reference-level test folds (SROCC)")
print(f"{'dataset':<10}{'n':>3}{'OneAlign':>18}{'LoRA SigLIP':>20}{'diff':>9}"
      f"{'p':>9}{'p corr':>9}  note")
for D in N:
    try:
        z = np.load(f"cache/{D}_onealign.npz", allow_pickle=True)
    except FileNotFoundError:
        print(f"{D:<10} no OneAlign scores")
        continue
    s = dict(zip([str(n) for n in z["names"]], z["feats"]))
    sp = json.load(open(f"splits/{D}_reference.json"))
    mos = pd.read_csv(f"manifests/{D}.csv").set_index("image")["mos"]
    sign = -1.0 if D in LOWER_IS_BETTER else 1.0

    qa = {}
    for i in range(N[D]):
        t = [str(n) for n in sp[i]["test"]]
        r = stats.spearmanr([s[n] for n in t], mos.loc[t].values).correlation
        qa[i] = sign * r

    lo = {}
    for f in glob.glob(f"results/{D}_{D}_reference_s*_{MAIN}.json"):
        d = json.load(open(f))
        # re-check the fields, so a filename change cannot silently reintroduce the bug
        if d.get("full_ft") or (d.get("peft") or "lora") != "lora":
            continue
        if int(d.get("rank", 8)) != 8 or d.get("targets") != "q_proj,v_proj":
            continue
        if d.get("crops", 1) != 1 or d.get("loss") != "full":
            continue
        if (d.get("backbone") or "siglip") != "siglip":
            continue
        idx = d["split_idx"]
        assert idx not in lo, f"two files for {D} fold {idx}: configuration not unique"
        lo[idx] = d["test_srocc"]

    k = sorted(set(qa) & set(lo))
    if len(k) < 3:
        print(f"{D:<10} only {len(k)} paired folds")
        continue
    a = np.array([qa[i] for i in k])          # OneAlign
    b = np.array([lo[i] for i in k])          # ours
    p_plain = stats.ttest_rel(b, a).pvalue
    _, p_corr = nb_ttest(b - a, len(k))
    note = "contaminated: in OneAlign training data" if D in SEEN else ""
    print(f"{D:<10}{len(k):>3}"
          f"{a.mean():>11.3f}+-{a.std(ddof=1):<5.3f}"
          f"{b.mean():>13.3f}+-{b.std(ddof=1):<5.3f}"
          f"{np.mean(b - a):>+9.3f}{p_plain:>9.4f}{p_corr:>9.4f}  {note}")
