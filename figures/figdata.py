"""
Single source of truth for every number plotted in the figures.
All values are copied from the manuscript tables so that figures and tables
cannot disagree:
  REF, IMG          <- Table ref_srocc, Table img
  FROZEN, LORA      <- Table backbone
  ABLATION          <- Table ablation
  EFFICIENCY        <- Table efficiency
"""

SYNTH = ["TID2013", "CSIQ", "KADID-10k", "PIPAL"]
ALL6 = ["TID2013", "CSIQ", "KADID-10k", "PIPAL", "LIVE-itW", "KonIQ-10k"]

# Trained methods, in the order they appear in the tables.
TRAINED = ["HyperIQA", "CLIP-IQA+", "DBCNN", "TOPIQ", "StairIQA",
           "SigLIP frozen", "SigLIP + LoRA"]

# Training-free metrics (the control).
FREE = ["BRISQUE", "NIQE", "IL-NIQE"]

# ---- Reference-level SROCC, four synthetic databases -----------------------
REF = {
    "HyperIQA":      [0.686, 0.781, 0.827, 0.565],
    "CLIP-IQA+":     [0.738, 0.789, 0.789, 0.541],
    "DBCNN":         [0.748, 0.913, 0.828, 0.581],
    "TOPIQ":         [0.753, 0.872, 0.876, 0.583],
    "StairIQA":      [0.721, 0.844, 0.855, 0.601],
    "SigLIP frozen": [0.766, 0.861, 0.854, 0.555],
    "SigLIP + LoRA": [0.853, 0.922, 0.926, 0.671],
    "BRISQUE":       [0.371, 0.558, 0.332, 0.214],
    "NIQE":          [0.314, 0.629, 0.382, 0.153],
    "IL-NIQE":       [0.494, 0.832, None, None],
}

# ---- Image-level SROCC, four synthetic databases ---------------------------
IMG = {
    "HyperIQA":      [0.835, 0.878, 0.930, 0.809],
    "CLIP-IQA+":     [0.899, 0.946, 0.900, 0.671],
    "DBCNN":         [0.951, 0.977, 0.952, 0.753],
    "TOPIQ":         [0.958, 0.973, 0.965, 0.808],
    "StairIQA":      [0.959, 0.978, 0.967, 0.811],
    "SigLIP frozen": [0.927, 0.954, 0.942, 0.744],
    "SigLIP + LoRA": [0.952, 0.969, 0.966, 0.818],
    "BRISQUE":       [0.366, 0.550, 0.330, 0.214],
    "NIQE":          [0.310, 0.623, 0.380, 0.153],
    "IL-NIQE":       [0.486, 0.822, None, None],
}

# ---- Reference-level, all six databases, for the headroom analysis ---------
FROZEN6 = [0.766, 0.861, 0.854, 0.555, 0.785, 0.883]
LORA6 = [0.853, 0.922, 0.926, 0.671, 0.896, 0.950]
# Gains as compare_backbones.py reports them, from unrounded per-fold means.
# They differ from LORA6 - FROZEN6 by at most 0.001 on two databases.
GAIN6 = [0.087, 0.060, 0.072, 0.116, 0.111, 0.068]

# ---- Ablations: KADID-10k, KonIQ-10k, reference-level ----------------------
RANK_SWEEP = {  # LoRA rank -> (KADID, KonIQ)
    4: (0.921, 0.949),
    8: (0.926, 0.950),
    16: (0.933, 0.950),
    32: (0.937, 0.951),
}
VARIANTS = {  # label -> (KADID, KonIQ)
    "q/v (main)":      (0.926, 0.950),
    "q/k/v/out":       (0.934, 0.950),
    "MLP (fc1/fc2)":   (0.935, 0.944),
    "DoRA":            (0.929, 0.950),
    r"AdaLoRA 12$\to$8": (0.903, 0.943),
    "Full fine-tune":  (0.925, 0.946),
    "MSE only":        (0.923, 0.948),
    "MSE + PLCC":      (0.930, 0.949),
    "Five-crop":       (0.937, 0.953),
}
# Between-fold standard deviation of the main configuration, for the band.
MAIN_STD = {"KADID-10k": 0.011, "KonIQ-10k": 0.002}

# ---- Efficiency, one RTX 3090 ---------------------------------------------
# label -> (train img/s, train GB, infer img/s, storage MB, KADID SROCC)
EFFICIENCY = {
    "Frozen":         (40.3, 2.04, 52.5, 2.75, 0.854),
    "LoRA (ours)":    (17.4, 3.62, 49.3, 6.55, 0.926),
    "LoRA, 5-crop":   (3.6, 4.11, 11.9, 6.55, 0.937),
    "Full fine-tune": (14.1, 8.06, 50.2, 1636.3, 0.925),
    "SigLIP2 + LoRA": (11.9, 6.23, 36.0, 6.55, 0.933),
}


def ranks(values):
    """Competition-free ranks, 1 = best (highest). Input may contain None."""
    pairs = [(v, i) for i, v in enumerate(values) if v is not None]
    pairs.sort(key=lambda p: -p[0])
    out = [None] * len(values)
    for r, (_, i) in enumerate(pairs, start=1):
        out[i] = r
    return out


def spearman(x, y):
    from scipy.stats import spearmanr
    return spearmanr(x, y)
