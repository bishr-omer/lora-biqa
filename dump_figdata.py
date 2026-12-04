#!/usr/bin/env python
"""Dump everything the protocol figure needs into one small JSON, so the figure can
be rendered somewhere that has matplotlib. Uses only numpy/pandas/scipy."""
import glob, json, os
import numpy as np
import pandas as pd
from scipy import stats

DSETS = ["tid2013", "csiq", "kadid10k", "pipal"]
FREE = ["brisque", "niqe", "ilniqe"]

def proto_of(sf):
    s = str(sf)
    return "reference" if "_reference" in s else ("image" if "_image" in s else None)

out = {}
def add(ds, pr, m, i, v):
    if v is None or not np.isfinite(v): return
    out.setdefault(f"{ds}|{pr}|{m}", {})[str(i)] = float(v)

for p in glob.glob("results_bl/*.json"):
    try: d = json.load(open(p))
    except Exception: continue
    pr = proto_of(d.get("split_file", ""))
    m = d.get("method") or ("stairiqa" if "stairiqa" in os.path.basename(p) else None)
    if pr and m and d.get("dataset") in DSETS:
        add(d["dataset"], pr, m, d["split_idx"], d.get("test_srocc"))

for p in glob.glob("results/*.json"):
    try: d = json.load(open(p))
    except Exception: continue
    pr = proto_of(d.get("split_file", ""))
    if not pr or d.get("dataset") not in DSETS: continue
    if d.get("model") != "siglip" or d.get("xeval") or d.get("select") == "last": continue
    if d.get("loss") != "full" or d.get("crops", 1) != 1: continue
    if (d.get("backbone") or "siglip") != "siglip": continue
    if d.get("frozen"):
        m = "SigLIP frozen"
    else:
        if d.get("full_ft") or (d.get("peft") or "lora") != "lora": continue
        if int(d.get("rank", 8)) != 8: continue
        if d.get("targets", "q_proj,v_proj") != "q_proj,v_proj": continue
        m = "SigLIP LoRA"
    add(d["dataset"], pr, m, d["split_idx"], d.get("test_srocc"))

for f in glob.glob("nrfree/*.npz"):
    b = os.path.basename(f)[:-4]
    ds = next((x for x in sorted(DSETS, key=len, reverse=True) if b.startswith(x + "_")), None)
    if ds is None: continue
    me = b[len(ds) + 1:]
    if me not in FREE: continue
    z = np.load(f, allow_pickle=True)
    s = dict(zip([str(x) for x in z["names"]], z["scores"]))
    man = pd.read_csv(f"manifests/{ds}.csv").set_index("image")["mos"]
    sl = -1.0 if ds == "csiq" else 1.0
    for pr in ("reference", "image"):
        sp = f"splits/{ds}_{pr}.json"
        if not os.path.exists(sp): continue
        for i, fold in enumerate(json.load(open(sp))):
            t = [n for n in fold["test"] if np.isfinite(s.get(n, np.nan))]
            if len(t) < 20: continue
            add(ds, pr, me, i,
                stats.spearmanr(-np.array([s[n] for n in t]), sl * man.loc[t].values).correlation)

json.dump(out, open("figdata.json", "w"), indent=1)
print(f"wrote figdata.json with {len(out)} cells")
for k in sorted(out):
    v = np.array(list(out[k].values()))
    print(f"  {k:<36} {v.mean():.3f} (n={len(v)})")
