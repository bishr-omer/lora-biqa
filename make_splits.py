# ======================================================================
# make_splits.py  --  cluster version. CPU only, run from anywhere:
#   python make_splits.py
# Reads   $PROJ/datasets/<name>/...   (any layout inside each folder)
# Writes  $PROJ/manifests/<name>.csv  and  $PROJ/splits/<name>_<mode>.json
# ======================================================================
import os, glob, json, shutil
import numpy as np
import pandas as pd

OUT = os.environ.get("PROJ", "/ghome/bishr/biqa-revision")
DS_ROOT = os.path.join(OUT, "datasets")
K = 5                              # folds: test = f, val = f+1, train = rest

# ---------------------------------------------------------------- paths
# Set a path to None to skip that dataset.
PATHS = {name: os.path.join(DS_ROOT, name) for name in
         ("tid2013", "kadid10k", "koniq10k", "liveitw", "pipal", "csiq")}

EXPECTED_REFS = {"tid2013": 25, "kadid10k": 81, "csiq": 30, "pipal": 200}
EXPECTED_IMGS = {"tid2013": 3000, "kadid10k": 10125, "koniq10k": 10073,
                 "liveitw": 1162, "pipal": 23200, "csiq": 866}

# repeats, folds used per repeat (None = all K)
PLAN = {"tid2013": (2, None), "csiq": (2, None),
        "kadid10k": (1, None), "koniq10k": (1, None), "liveitw": (1, None),
        "pipal": (1, None)}
# PIPAL uses all K folds, matching NFOLDS in final_tables.py and Table 2 of the
# paper. An earlier compute-saving setting of (1, 3) here produces only 3 PIPAL
# folds, and final_tables.py then reports "missing folds [3, 4]".

SYNTHETIC = {"tid2013", "kadid10k", "csiq", "pipal"}  # LIVE-MD dropped (shared pristine images)


# ---------------------------------------------------------------- helpers
def find_one(pattern, root=DS_ROOT):
    hits = glob.glob(f"{root}/**/{pattern}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern}")
    return hits[0]


# ---------------------------------------------------------------- manifests
def manifest_tid2013(root):
    rows = []
    with open(find_one("mos_with_names.txt", root)) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            mos, name = parts
            rows.append((name, name[:3].lower(), float(mos)))      # i01_01_1.bmp -> i01
    return pd.DataFrame(rows, columns=["image", "ref", "mos"])

def manifest_kadid10k(root):
    d = pd.read_csv(find_one("dmos.csv", root))
    return pd.DataFrame({"image": d.dist_img, "ref": d.ref_img, "mos": d.dmos})

def manifest_koniq10k(root):
    csvs = glob.glob(f"{root}/**/*.csv", recursive=True)
    for p in csvs:
        d = pd.read_csv(p)
        if "image_name" in d.columns and "MOS" in d.columns:
            print(f"  using {p}")
            return pd.DataFrame({"image": d.image_name, "ref": d.image_name, "mos": d.MOS})
    raise FileNotFoundError(f"no KonIQ csv with image_name/MOS columns. Found: {csvs}")

def manifest_liveitw(root):
    from scipy.io import loadmat
    mos_path = find_one("AllMOS_release.mat", root)
    img_path = os.path.join(os.path.dirname(mos_path), "AllImages_release.mat")
    mos = loadmat(mos_path)["AllMOS_release"].squeeze()
    imgs = [str(x[0][0]) for x in loadmat(img_path)["AllImages_release"]]
    imgs, mos = imgs[7:], mos[7:]          # first 7 are the training images, standard practice
    return pd.DataFrame({"image": imgs, "ref": imgs, "mos": mos.astype(float)})

def manifest_pipal(root):
    rows = []
    for p in glob.glob(f"{root}/**/*.txt", recursive=True) + \
             glob.glob(f"{root}/**/*.csv", recursive=True):
        for line in open(p, errors="ignore"):
            parts = line.strip().replace(" ", ",").split(",")
            if len(parts) >= 2 and parts[0].startswith("A") and "_" in parts[0]:
                try:
                    rows.append((parts[0], parts[0].split("_")[0], float(parts[1])))
                except ValueError:
                    pass
    if not rows:
        raise FileNotFoundError("no PIPAL label lines like A0001_00_00.bmp,score found")
    return pd.DataFrame(rows, columns=["image", "ref", "mos"]).drop_duplicates("image")

def manifest_csiq(root):
    root = os.path.dirname(find_one("csiq.csv", root))
    d = pd.read_csv(os.path.join(root, "csiq.csv"))
    d = d.loc[:, ~d.columns.str.startswith("Unnamed")]
    tag = {"noise": "awgn", "jpeg": "jpeg", "jpeg 2000": "jpeg2000",
           "fnoise": "fnoise", "blur": "blur", "contrast": "contrast"}
    files = {}
    for p in glob.glob(os.path.join(root, "dst_imgs", "**", "*.png"), recursive=True):
        ref, t, lev = os.path.basename(p).split(".")[:3]
        files[(ref.lower(), t.lower(), int(lev))] = os.path.basename(p)
    rows, missing = [], []
    for _, r in d.iterrows():
        key = (str(r["image"]).lower(), tag[str(r["dst_type"]).strip().lower()], int(r["dst_lev"]))
        if key in files:
            rows.append((files[key], key[0], float(r["dmos"])))
        else:
            missing.append(key)
    assert not missing, f"CSIQ rows with no image file: {missing[:5]} ({len(missing)} total)"
    return pd.DataFrame(rows, columns=["image", "ref", "mos"])

MANIFEST_FN = {"tid2013": manifest_tid2013, "kadid10k": manifest_kadid10k,
               "koniq10k": manifest_koniq10k, "liveitw": manifest_liveitw,
               "pipal": manifest_pipal, "csiq": manifest_csiq}


# ---------------------------------------------------------------- splitting
def grouped_folds(groups, k, seed):
    rng = np.random.default_rng(seed)
    g = np.array(sorted(groups))
    rng.shuffle(g)
    return [set(x) for x in np.array_split(g, k)]

def make_splits(df, name, mode):
    repeats, n_used = PLAN[name]
    key = "ref" if mode == "reference" else "image"
    splits = []
    for r in range(repeats):
        seed = 1000 * (r + 1)
        folds = grouped_folds(df[key].unique(), K, seed)
        for f in range(K if n_used is None else n_used):
            test_g, val_g = folds[f], folds[(f + 1) % K]
            part = np.where(df[key].isin(test_g), "test",
                   np.where(df[key].isin(val_g), "val", "train"))
            s = {"dataset": name, "mode": mode, "repeat": r, "fold": f, "seed": seed}
            for p in ("train", "val", "test"):
                m = part == p
                s[p] = df.image[m].tolist()
                s[p + "_refs"] = sorted(df.ref[m].unique().tolist())
            splits.append(s)
    return splits

def check(df, splits, name, mode):
    assert df.image.is_unique, f"{name}: duplicate image names in manifest"
    if name in EXPECTED_IMGS and len(df) != EXPECTED_IMGS[name]:
        print(f"  WARNING {name}: {len(df)} images, expected {EXPECTED_IMGS[name]}")
    if name in EXPECTED_REFS:
        n = df.ref.nunique()
        assert n == EXPECTED_REFS[name], f"{name}: {n} refs, expected {EXPECTED_REFS[name]}"
    for s in splits:
        tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
        assert not (tr & va or tr & te or va & te), "image overlap"
        assert len(tr | va | te) == len(df), "images missing"
        if mode == "reference":
            R = [set(s[p + "_refs"]) for p in ("train", "val", "test")]
            assert not (R[0] & R[1] or R[0] & R[2] or R[1] & R[2]), "REFERENCE OVERLAP"
    if mode == "reference" and PLAN[name][1] is None:
        for r in {s["repeat"] for s in splits}:
            tested = [x for s in splits if s["repeat"] == r for x in s["test_refs"]]
            assert sorted(tested) == sorted(df.ref.unique()), "a ref not tested exactly once"

def summarize(splits, n=2):
    for s in splits[:n]:
        print(f"    r{s['repeat']} f{s['fold']}: "
              f"train {len(s['train'])} ({len(s['train_refs'])} refs) | "
              f"val {len(s['val'])} ({len(s['val_refs'])}) | "
              f"test {len(s['test'])} ({len(s['test_refs'])})")

def load_split(path, idx):
    """For training scripts: returns (train, val, test) image-name lists."""
    with open(path) as f:
        s = json.load(f)[idx]
    return s["train"], s["val"], s["test"]


# ---------------------------------------------------------------- run
os.makedirs(f"{OUT}/manifests", exist_ok=True)
os.makedirs(f"{OUT}/splits", exist_ok=True)
report = {}

for name, path in PATHS.items():
    if not os.path.isdir(path):
        report[name] = "skipped (folder not uploaded yet)"
        continue
    try:
        df = MANIFEST_FN[name](path)
        df.to_csv(f"{OUT}/manifests/{name}.csv", index=False)
        modes = ("reference", "image") if name in SYNTHETIC else ("reference",)
        for mode in modes:
            sp = make_splits(df, name, mode)
            check(df, sp, name, mode)
            with open(f"{OUT}/splits/{name}_{mode}.json", "w") as f:
                json.dump(sp, f)
            print(f"{name} [{mode}]: {len(df)} images, {df.ref.nunique()} groups, {len(sp)} splits")
            summarize(sp)
        report[name] = "OK"
    except Exception as e:
        report[name] = f"FAILED: {type(e).__name__}: {e}"
        print(f"{name}: FAILED -> {e}")

print("\n==== SUMMARY ====")
for k, v in report.items():
    print(f"{k:10s} {v}")

print(f"\nWrote {OUT}/manifests and {OUT}/splits")
