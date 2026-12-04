#!/usr/bin/env python
"""The paper's main tables, built with STRICT configuration filtering.

bl_summary.py matched any file containing "_lora-", which silently averaged the rank
and target-module ablations into the main SigLIP LoRA row on KADID and KonIQ (the two
ablation datasets). This script pins every field of the main configuration instead.

  python final_tables.py            # SROCC
  python final_tables.py plcc       # PLCC
"""
import glob, json, os, sys
import numpy as np
from scipy import stats

METRIC = sys.argv[1] if len(sys.argv) > 1 else "srocc"
K = f"test_{METRIC}"
DSETS = ["tid2013", "csiq", "kadid10k", "pipal", "liveitw", "koniq10k"]
NFOLDS = {"tid2013": 10, "csiq": 10, "kadid10k": 5, "pipal": 5, "liveitw": 5, "koniq10k": 5}
TRAINED = ["brisque", "niqe", "ilniqe"]          # never fitted to our folds
ORDER = (["brisque", "niqe", "ilniqe"]
         + ["hyperiqa", "clipiqa+", "dbcnn", "topiq", "stairiqa"]
         + ["SigLIP frozen", "SigLIP LoRA"])
LOWER_IS_BETTER_LABEL = {"csiq"}
LOWER_IS_BETTER_METRIC = {"brisque", "niqe", "ilniqe", "piqe"}

def proto_of(split_file):
    s = str(split_file)
    return "reference" if "_reference" in s else ("image" if "_image" in s else None)

def add(out, key, idx, val):
    if val is None or not np.isfinite(val):
        return
    out.setdefault(key, {})[idx] = float(val)

def load_trained():
    """{(dataset, proto, method): {fold: value}} for everything we trained ourselves."""
    out = {}
    # --- pyiqa baselines and StairIQA
    for p in glob.glob("results_bl/*.json"):
        try: d = json.load(open(p))
        except Exception: continue
        pr = proto_of(d.get("split_file", ""))
        if pr is None: continue
        m = d.get("method")
        if m is None and "stairiqa" in os.path.basename(p):
            m = "stairiqa"
        if m is None: continue
        add(out, (d["dataset"], pr, m), d["split_idx"], d.get(K))
    # --- our own model, main configuration ONLY
    for p in glob.glob("results/*.json"):
        try: d = json.load(open(p))
        except Exception: continue
        pr = proto_of(d.get("split_file", ""))
        if pr is None: continue
        if d.get("model") != "siglip": continue          # excludes the fusion runs
        if d.get("xeval"): continue
        if d.get("select") == "last": continue
        if (d.get("backbone") or "siglip") != "siglip": continue
        if d.get("loss") != "full" or d.get("crops", 1) != 1: continue
        if d.get("frozen"):
            m = "SigLIP frozen"
        else:
            if d.get("full_ft"): continue
            if (d.get("peft") or "lora") != "lora": continue
            if int(d.get("rank", 8)) != 8: continue
            if d.get("targets", "q_proj,v_proj") != "q_proj,v_proj": continue
            m = "SigLIP LoRA"
        add(out, (d["dataset"], pr, m), d["split_idx"], d.get(K))
    return out

def load_trainfree():
    """Training-free metrics: one score per image, so fold SROCC is computed here."""
    import pandas as pd
    out = {}
    for f in glob.glob("nrfree/*.npz"):
        b = os.path.basename(f)[:-4]
        ds = next((x for x in sorted(DSETS, key=len, reverse=True) if b.startswith(x + "_")), None)
        if ds is None: continue
        me = b[len(ds) + 1:]
        z = np.load(f, allow_pickle=True)
        s = dict(zip([str(x) for x in z["names"]], z["scores"]))
        man = pd.read_csv(f"manifests/{ds}.csv").set_index("image")["mos"]
        sm = -1.0 if me in LOWER_IS_BETTER_METRIC else 1.0
        sl = -1.0 if ds in LOWER_IS_BETTER_LABEL else 1.0
        for pr in ("reference", "image"):
            sp_path = f"splits/{ds}_{pr}.json"
            if not os.path.exists(sp_path): continue
            for i, fold in enumerate(json.load(open(sp_path))):
                t = [n for n in fold["test"] if np.isfinite(s.get(n, np.nan))]
                if len(t) < 20: continue
                x = sm * np.array([s[n] for n in t]); y = sl * man.loc[t].values
                if METRIC == "srocc":
                    v = stats.spearmanr(x, y).correlation
                else:
                    v = stats.pearsonr(x, y)[0]
                add(out, (ds, pr, me), i, v)
    return out

def cell(v):
    if not v: return "--"
    a = np.array(list(v.values()), float)
    return f"{a.mean():.3f}+-{a.std(ddof=1) if len(a) > 1 else 0:.3f} ({len(a)})"

def table(D, proto):
    ds = [x for x in DSETS if any(k[0] == x and k[1] == proto for k in D)]
    print(f"\n=== {proto.upper()}-LEVEL {METRIC.upper()}, mean +- std (n folds) ===")
    print(f"{'method':<16}" + "".join(f"{x:>22}" for x in ds))
    for m in ORDER:
        if not any((x, proto, m) in D for x in ds): continue
        label = m + (" *" if m in TRAINED else "")
        print(f"{label:<16}" + "".join(f"{cell(D.get((x, proto, m))):>22}" for x in ds))
    print("  * not trained on our folds; shown for reference, not as a tuned baseline")
    # ranking among trained methods only
    trained = [m for m in ORDER if m not in TRAINED and any((x, proto, m) in D for x in ds)]
    print(f"\n  rank among trained methods (1 = best)")
    for x in ds:
        have = [(np.mean(list(D[(x, proto, m)].values())), m) for m in trained if (x, proto, m) in D]
        have.sort(reverse=True)
        print(f"    {x:<11} " + "  >  ".join(m for _, m in have))

def missing(D):
    print("\n=== MISSING CELLS ===")
    gaps = 0
    for m in ORDER:
        for x in DSETS:
            for proto in ("reference", "image"):
                if proto == "image" and x in ("liveitw", "koniq10k"): continue
                v = D.get((x, proto, m))
                if v is None: continue
                lack = sorted(set(range(NFOLDS[x])) - set(v))
                if lack:
                    gaps += 1
                    print(f"  {m:<16}{x:<11}{proto:<11} missing folds {lack}")
    print("  none" if not gaps else f"  {gaps} incomplete cells")

if __name__ == "__main__":
    D = load_trained()
    try:
        D.update(load_trainfree())
    except Exception as e:
        print(f"(training-free metrics skipped: {e})")
    print(f"metric {METRIC} | {len(D)} cells")
    table(D, "reference")
    table(D, "image")
    missing(D)
