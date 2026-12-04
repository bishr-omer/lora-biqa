#!/usr/bin/env python
"""Ablation summary: group results/ runs by configuration."""
import json, glob
import numpy as np
from scipy import stats


def nb_ttest(d, K):
    """Nadeau-Bengio corrected resampled t-test, as used elsewhere in the paper."""
    d = np.asarray(d, float); n = len(d)
    v = d.var(ddof=1)
    if n < 2 or v <= 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt((1.0 / n + 1.0 / max(1, K - 2)) * v)
    return t, 2 * stats.t.sf(abs(t), df=n - 1)


def holm(ps):
    n = len(ps); idx = np.argsort(ps); adj = np.empty(n); run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (n - r) * ps[i]); adj[i] = min(1.0, run)
    return adj

def load():
    rows = []
    for p in glob.glob("results/*.json"):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if d.get("model") != "siglip" or d.get("xeval") or d.get("select") == "last":
            continue
        if (d.get("backbone") or "siglip") != "siglip" or d.get("frozen"):
            continue
        if "_reference" not in str(d.get("split_file", "")):
            continue
        if d["dataset"] not in ("kadid10k", "koniq10k"):
            continue
        cfg = ("full-ft" if d.get("full_ft") else
               f"{d.get('peft', 'lora')}-r{d['rank']}/{d['targets'].replace('_proj','')}")
        cfg += f"/{d['loss']}/c{d['crops']}"
        rows.append((cfg, d["dataset"], d["split_idx"], d["test_srocc"],
                     d.get("efficiency", {})))
    return rows

rows = load()
cfgs = sorted({r[0] for r in rows})
base = "lora-r8/q,v/full/c1"
print(f"{'configuration':<26}{'kadid10k':>20}{'koniq10k':>20}{'s/ep':>8}{'GB':>6}{'train par':>12}")
for c in cfgs:
    cells, eff = [], [r[4] for r in rows if r[0] == c and r[4]]
    for d in ("kadid10k", "koniq10k"):
        v = [r[3] for r in rows if r[0] == c and r[1] == d]
        cells.append(f"{np.mean(v):.3f}+-{np.std(v, ddof=1) if len(v) > 1 else 0:.3f} ({len(v)})"
                     if v else "--")
    g = lambda k: np.mean([e.get(k, np.nan) for e in eff]) if eff else float("nan")
    mark = "  <= main" if c == base else ""
    print(f"{c:<26}" + "".join(f"{x:>20}" for x in cells) +
          f"{g('sec_per_epoch'):>8.0f}{g('peak_gpu_gb'):>6.1f}{g('trainable_lora'):>12.0f}{mark}")

print("\nvs main configuration (" + base + ")")
print("p: plain paired t-test. p corr: Nadeau-Bengio corrected resampled test.")
print("Holm applied to the corrected p across every comparison in this table.")
print(f"  {'configuration':<24}{'dataset':<10}{'n':>3}{'this':>8}{'main':>8}"
      f"{'delta':>9}{'p':>9}{'p corr':>9}{'p adj':>9}")
recs, ps = [], []
for c in cfgs:
    if c == base:
        continue
    for d in ("kadid10k", "koniq10k"):
        a = {r[2]: r[3] for r in rows if r[0] == base and r[1] == d}
        b = {r[2]: r[3] for r in rows if r[0] == c and r[1] == d}
        k = sorted(set(a) & set(b))
        if len(k) < 3:
            continue
        va, vb = np.array([a[i] for i in k]), np.array([b[i] for i in k])
        t, p = stats.ttest_rel(vb, va)
        _, pc = nb_ttest(vb - va, len(k))
        recs.append((c, d, len(k), vb.mean(), va.mean(), p, pc)); ps.append(pc)
if recs:
    adj = holm(np.array(ps))
    n_plain = 0
    for (c, d, n, mb, ma, p, pc), pa in zip(recs, adj):
        n_plain += int(p < 0.05)
        print(f"  {c:<24}{d:<10}{n:>3}{mb:>8.3f}{ma:>8.3f}{mb-ma:>+9.3f}"
              f"{p:>9.4f}{pc:>9.4f}{pa:>9.4f}" + ("  *" if pa < 0.05 else ""))
    print(f"\n  {int((adj < 0.05).sum())}/{len(recs)} significant after Holm on the "
          f"CORRECTED test ({n_plain}/{len(recs)} on the uncorrected paired t-test)")
