#!/usr/bin/env python
"""Significance tests, CIs and protocol-sensitivity analysis.
Reads results_bl/ (pyiqa baselines) and results/ (SigLIP frozen / LoRA)."""
import json, glob, os, sys
import numpy as np
from scipy import stats

DSETS = ["tid2013", "csiq", "kadid10k", "pipal", "liveitw", "koniq10k"]
BL = ["dbcnn", "hyperiqa", "topiq", "clipiqa+", "stairiqa"]
ORDER = BL + ["SigLIP frozen", "SigLIP LoRA"]
METRIC = sys.argv[1] if len(sys.argv) > 1 else "srocc"
K = f"test_{METRIC}"

def load():
    """{(dataset, proto, method): {split: value}}"""
    out = {}
    for p in glob.glob("results_bl/*.json"):
        d = json.load(open(p))
        sf = str(d.get("split_file", ""))
        proto = "reference" if "_reference" in sf else ("image" if "_image" in sf else None)
        if proto is None or d.get(K) is None:
            continue
        m = d.get("method") or ("stairiqa" if "stairiqa" in os.path.basename(p) else None)
        if m is None:
            continue
        out.setdefault((d["dataset"], proto, m), {})[d["split_idx"]] = d[K]
    for p in glob.glob("results/*.json"):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if d.get("model") != "siglip" or d.get("xeval") or d.get("select") == "last":
            continue
        if d.get("crops", 1) != 1 or d.get("loss") != "full":
            continue
        if (d.get("backbone") or "siglip") != "siglip":
            continue
        sf = str(d.get("split_file", ""))
        proto = "reference" if "_reference" in sf else ("image" if "_image" in sf else None)
        if proto is None or d.get(K) is None:
            continue
        # Pin the main adapter configuration. Without this the rank, target-module,
        # PEFT-variant and full-fine-tuning runs (KADID and KonIQ only) land on the
        # same (dataset, protocol, fold) key and silently overwrite the main result.
        if d.get("frozen"):
            m = "SigLIP frozen"
        else:
            if d.get("full_ft"):
                continue
            if (d.get("peft") or "lora") != "lora":
                continue
            if int(d.get("rank", 8)) != 8:
                continue
            if d.get("targets", "q_proj,v_proj") != "q_proj,v_proj":
                continue
            m = "SigLIP LoRA"
        out.setdefault((d["dataset"], proto, m), {})[d["split_idx"]] = d[K]
    return out

def nb_ttest(d, K):
    """Nadeau-Bengio corrected resampled t-test (2003).

    A plain paired t-test across K-fold results assumes the folds are
    independent. They are not: consecutive training sets share most of their
    data, so the variance of the mean difference is understated and the test is
    anti-conservative. The correction replaces var(d)/K with
    (1/K + n_test/n_train) * var(d).

    Our grouped K-fold uses one fold for test, one for validation and K-2 for
    training, so n_test / n_train = 1 / (K - 2).
    """
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return np.nan, np.nan
    ratio = 1.0 / max(1, K - 2)
    var = d.var(ddof=1)
    if var <= 0:
        return np.inf * np.sign(d.mean()), 0.0
    t = d.mean() / np.sqrt((1.0 / n + ratio) * var)
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return t, p


def holm(ps):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    n = len(ps)
    idx = np.argsort(ps)
    adj = np.empty(n)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (n - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj

def ci(v, conf=0.95):
    v = np.asarray(v, float)
    if len(v) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.5 + conf / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return (v.mean() - h, v.mean() + h)

def ci_table(D, proto):
    ds = [d for d in DSETS if any(k[0] == d and k[1] == proto for k in D)]
    print(f"\n=== {proto.upper()}-LEVEL: mean {METRIC.upper()} with 95% CI over splits ===")
    print(f"{'method':<16}" + "".join(f"{d:>24}" for d in ds))
    for m in ORDER:
        cells = []
        for d in ds:
            v = list(D.get((d, proto, m), {}).values())
            if not v:
                cells.append("--")
                continue
            lo, hi = ci(v)
            cells.append(f"{np.mean(v):.3f} [{lo:.3f},{hi:.3f}]")
        print(f"{m:<16}" + "".join(f"{c:>24}" for c in cells))

def vs_baselines(D, proto, ours="SigLIP LoRA"):
    print(f"\n=== {proto.upper()}-LEVEL: {ours} vs each baseline, paired over splits ===")
    print("t/p: plain paired t-test. tc/pc: Nadeau-Bengio corrected resampled t-test,")
    print("which accounts for the overlapping training sets of K-fold. Holm applied to the")
    print("corrected p within this protocol family; * = adjusted corrected p < 0.05.")
    print(f"{'dataset':<11}{'baseline':<11}{'n':>3}{'ours':>8}{'base':>8}{'delta':>9}"
          f"{'t':>7}{'p':>8}{'tc':>7}{'pc':>8}{'pc adj':>8}")
    recs, ps = [], []
    for d in DSETS:
        a = D.get((d, proto, ours), {})
        if not a:
            continue
        for b in BL:
            e = D.get((d, proto, b), {})
            k = sorted(set(a) & set(e))
            if len(k) < 3:
                continue
            va = np.array([a[i] for i in k]); vb = np.array([e[i] for i in k])
            t, p = stats.ttest_rel(va, vb)
            tc, pc = nb_ttest(va - vb, len(k))
            recs.append((d, b, len(k), va.mean(), vb.mean(), t, p, tc, pc)); ps.append(pc)
    if not recs:
        print("  no paired data")
        return
    adj = holm(np.array(ps))
    n_plain = 0
    for (d, b, n, ma, mb, t, p, tc, pc), pa in zip(recs, adj):
        flag = "  *" if pa < 0.05 else ""
        n_plain += int(p < 0.05)
        print(f"{d:<11}{b:<11}{n:>3}{ma:>8.3f}{mb:>8.3f}{ma - mb:>+9.3f}"
              f"{t:>7.2f}{p:>8.4f}{tc:>7.2f}{pc:>8.4f}{pa:>8.4f}{flag}")
    print(f"\n  {int((adj < 0.05).sum())}/{len(adj)} significant after Holm on the CORRECTED test")
    print(f"  (for reference, {n_plain}/{len(recs)} were significant on the uncorrected "
          f"paired t-test before any multiplicity adjustment)")

def protocol_sensitivity(D):
    print("\n=== PROTOCOL SENSITIVITY ===")
    print("Per dataset: method ranks under each protocol (1 = best), Spearman between rankings,")
    print("and spread = best mean minus worst mean (how far apart the protocol places methods).")
    for d in DSETS:
        ms = [m for m in ORDER if D.get((d, "reference", m)) and D.get((d, "image", m))]
        if len(ms) < 4:
            continue
        mr = {p: np.array([np.mean(list(D[(d, p, m)].values())) for m in ms])
              for p in ("reference", "image")}
        rk = {p: stats.rankdata(-mr[p]) for p in mr}
        rho, pv = stats.spearmanr(rk["reference"], rk["image"])
        print(f"\n  {d}  (n methods = {len(ms)})   Spearman between protocol rankings = {rho:+.3f} (p={pv:.3f})")
        print(f"    {'method':<16}{'ref mean':>10}{'ref rank':>10}{'img mean':>10}{'img rank':>10}{'rank shift':>12}")
        for i, m in enumerate(ms):
            sh = int(rk["reference"][i] - rk["image"][i])
            print(f"    {m:<16}{mr['reference'][i]:>10.3f}{int(rk['reference'][i]):>10d}"
                  f"{mr['image'][i]:>10.3f}{int(rk['image'][i]):>10d}{sh:>+12d}")
        print(f"    spread: reference {mr['reference'].max() - mr['reference'].min():.3f}   "
              f"image {mr['image'].max() - mr['image'].min():.3f}")

def inflation(D):
    print("\n=== PER-METHOD PROTOCOL INFLATION (image minus reference), paired over splits ===")
    print("infl/head = inflation divided by available headroom (1 - reference mean).")
    print("Raw inflation favours weaker methods by construction, so read the normalised column too.")
    print("p is the Nadeau-Bengio corrected resampled t-test.")
    print(f"{'method':<16}{'dataset':<11}{'n':>3}{'ref':>8}{'img':>8}{'infl':>9}{'infl/head':>11}{'p':>9}")
    rec = {}
    for m in ORDER:
        for d in DSETS:
            r = D.get((d, "reference", m), {}); i = D.get((d, "image", m), {})
            k = sorted(set(r) & set(i))
            if len(k) < 3:
                continue
            vr = np.array([r[x] for x in k]); vi = np.array([i[x] for x in k])
            t, p = nb_ttest(vi - vr, len(k))
            inf = vi.mean() - vr.mean()
            nrm = inf / max(1e-9, 1 - vr.mean())
            rec[(m, d)] = (inf, nrm)
            print(f"{m:<16}{d:<11}{len(k):>3}{vr.mean():>8.3f}{vi.mean():>8.3f}"
                  f"{inf:>+9.3f}{nrm:>11.3f}{p:>9.4f}")
    # does inflation explain the rank flips?
    print("\n=== DOES INFLATION EXPLAIN THE RANK FLIPS? ===")
    print("Spearman across methods, within each dataset, between inflation and rank shift")
    print("(rank shift = reference rank minus image rank; positive = the method looks")
    print(" relatively better under image-level splits).")
    for d in DSETS:
        ms = [m for m in ORDER if (m, d) in rec]
        if len(ms) < 4:
            continue
        mr = {p_: np.array([np.mean(list(D[(d, p_, m)].values())) for m in ms])
              for p_ in ("reference", "image")}
        shift = stats.rankdata(-mr["reference"]) - stats.rankdata(-mr["image"])
        for lbl, j in (("raw", 0), ("normalised", 1)):
            v = np.array([rec[(m, d)][j] for m in ms])
            rho, p_ = stats.spearmanr(v, shift)
            print(f"  {d:<11}{lbl:<12} rho={rho:+.3f}  p={p_:.3f}")

if __name__ == "__main__":
    D = load()
    print(f"metric: {METRIC}   cells loaded: {len(D)}")
    for proto in ("reference", "image"):
        ci_table(D, proto)
        vs_baselines(D, proto)
    protocol_sensitivity(D)
    inflation(D)
