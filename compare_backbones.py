#!/usr/bin/env python
"""SigLIP vs SigLIP2, frozen vs LoRA, both protocols. Reads results/*.json."""
import json, glob, os, sys
import numpy as np
from scipy import stats

DSETS = ["tid2013", "csiq", "kadid10k", "pipal", "liveitw", "koniq10k"]
RES = sys.argv[1] if len(sys.argv) > 1 else "results"

def load():
    """rows: (dataset, protocol, backbone, adapt, split_idx, srocc, plcc, eff)"""
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, "*.json"))):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if d.get("model") != "siglip":          # skip fusion ("full") runs
            continue
        if d.get("xeval"):                      # skip cross-dataset runs
            continue
        if d.get("select") == "last":           # skip last-epoch diagnostics
            continue
        if d.get("crops", 1) != 1 or d.get("loss") != "full":
            continue
        # Pin the main adapter configuration. Without this the rank, target-module,
        # PEFT-variant and full-fine-tuning runs (KADID-10k and KonIQ-10k only) are
        # averaged into the LoRA rows and the backbone comparison is not like for like.
        if not d.get("frozen"):
            if d.get("full_ft"):
                continue
            if (d.get("peft") or "lora") != "lora":
                continue
            if int(d.get("rank", 8)) != 8:
                continue
            if d.get("targets", "q_proj,v_proj") != "q_proj,v_proj":
                continue
        sf = str(d.get("split_file", ""))
        proto = "reference" if "_reference" in sf else ("image" if "_image" in sf else None)
        if proto is None:
            continue
        rows.append(dict(
            dataset=d.get("dataset"), proto=proto,
            backbone=d.get("backbone") or "siglip",
            adapt="frozen" if d.get("frozen") else "lora",
            split=d.get("split_idx"),
            srocc=d.get("test_srocc"), plcc=d.get("test_plcc"),
            eff=d.get("efficiency", {}), best_epoch=d.get("best_epoch"),
        ))
    return rows

def pick(rows, ds, proto, bb, ad):
    r = [x for x in rows if x["dataset"] == ds and x["proto"] == proto
         and x["backbone"] == bb and x["adapt"] == ad]
    r.sort(key=lambda x: x["split"])
    return r

def cell(r):
    if not r:
        return "        --        "
    v = np.array([x["srocc"] for x in r], float)
    return f"{v.mean():.3f}+-{v.std(ddof=1) if len(v) > 1 else 0:.3f} ({len(v):2d})"

def table(rows, proto):
    ds = [d for d in DSETS if any(x["proto"] == proto and x["dataset"] == d for x in rows)]
    print(f"\n=== {proto.upper()}-LEVEL SROCC ===")
    print(f"{'config':<22}" + "".join(f"{d:>22}" for d in ds))
    for bb in ("siglip", "siglip2"):
        for ad in ("frozen", "lora"):
            name = f"{bb} {ad}"
            print(f"{name:<22}" + "".join(f"{cell(pick(rows, d, proto, bb, ad)):>22}" for d in ds))
    # LoRA gain over frozen, same backbone
    print(f"\n{'LoRA gain over frozen':<22}" + "".join(f"{d:>22}" for d in ds))
    for bb in ("siglip", "siglip2"):
        out = []
        for d in ds:
            f_, l_ = pick(rows, d, proto, bb, "frozen"), pick(rows, d, proto, bb, "lora")
            if not f_ or not l_:
                out.append("--")
                continue
            out.append(f"{np.mean([x['srocc'] for x in l_]) - np.mean([x['srocc'] for x in f_]):+.3f}")
        print(f"{bb:<22}" + "".join(f"{o:>22}" for o in out))

def protocol_gap(rows):
    print("\n=== PROTOCOL INFLATION (image-level minus reference-level SROCC) ===")
    ds = [d for d in DSETS if any(x["proto"] == "image" and x["dataset"] == d for x in rows)]
    print(f"{'config':<22}" + "".join(f"{d:>14}" for d in ds))
    for bb in ("siglip", "siglip2"):
        for ad in ("frozen", "lora"):
            out = []
            for d in ds:
                i_, r_ = pick(rows, d, "image", bb, ad), pick(rows, d, "reference", bb, ad)
                out.append("--" if not i_ or not r_ else
                           f"{np.mean([x['srocc'] for x in i_]) - np.mean([x['srocc'] for x in r_]):+.3f}")
            print(f"{bb + ' ' + ad:<22}" + "".join(f"{o:>14}" for o in out))

def paired_tests(rows):
    print("\n=== SigLIP2 vs SigLIP, paired over splits (LoRA) ===")
    print(f"{'dataset':<12}{'proto':<11}{'n':>3}{'siglip':>9}{'siglip2':>9}{'delta':>9}{'t':>8}{'p':>9}")
    for proto in ("reference", "image"):
        for d in DSETS:
            a = pick(rows, d, proto, "siglip", "lora")
            b = pick(rows, d, proto, "siglip2", "lora")
            ka = {x["split"]: x["srocc"] for x in a}
            kb = {x["split"]: x["srocc"] for x in b}
            k = sorted(set(ka) & set(kb))
            if len(k) < 3:
                continue
            va, vb = np.array([ka[i] for i in k]), np.array([kb[i] for i in k])
            t, p = stats.ttest_rel(vb, va)
            flag = "  *" if p < 0.05 else ""
            print(f"{d:<12}{proto:<11}{len(k):>3}{va.mean():>9.3f}{vb.mean():>9.3f}"
                  f"{vb.mean() - va.mean():>+9.3f}{t:>8.2f}{p:>9.4f}{flag}")

def efficiency(rows):
    print("\n=== EFFICIENCY (LoRA runs, mean over all splits/datasets) ===")
    print(f"{'backbone':<12}{'s/epoch':>9}{'peak GB':>9}{'img/s':>9}"
          f"{'LoRA par':>11}{'% of bb':>9}{'adapter MB':>12}{'best ep':>9}")
    for bb in ("siglip", "siglip2"):
        r = [x for x in rows if x["backbone"] == bb and x["adapt"] == "lora" and x["eff"]]
        if not r:
            continue
        g = lambda k: np.mean([x["eff"].get(k, np.nan) for x in r])
        print(f"{bb:<12}{g('sec_per_epoch'):>9.1f}{g('peak_gpu_gb'):>9.1f}"
              f"{g('test_images_per_sec'):>9.1f}{g('trainable_lora'):>11.0f}"
              f"{g('lora_fraction_pct'):>9.3f}{g('adapter_mb'):>12.2f}"
              f"{np.mean([x['best_epoch'] for x in r]):>9.1f}")

def missing(rows):
    want = {("tid2013", 10), ("csiq", 10), ("kadid10k", 5), ("pipal", 5), ("liveitw", 5), ("koniq10k", 5)}
    print("\n=== MISSING RUNS ===")
    gaps = 0
    for d, n in sorted(want):
        for proto in ("reference", "image"):
            if proto == "image" and d in ("liveitw", "koniq10k"):
                continue
            for bb in ("siglip", "siglip2"):
                for ad in ("frozen", "lora"):
                    have = {x["split"] for x in pick(rows, d, proto, bb, ad)}
                    lack = sorted(set(range(n)) - have)
                    if lack:
                        gaps += 1
                        print(f"  {d} {proto} {bb} {ad}: missing splits {lack}")
    print("  none" if not gaps else f"  {gaps} incomplete cells")

if __name__ == "__main__":
    rows = load()
    print(f"loaded {len(rows)} single-backbone runs from {RES}/")
    table(rows, "reference")
    table(rows, "image")
    protocol_gap(rows)
    paired_tests(rows)
    efficiency(rows)
    missing(rows)
