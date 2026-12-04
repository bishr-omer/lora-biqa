"""
nss_cache.py  --  138-d NSS features for every manifest image, using the paper's
extract_mvg_features() from extract_nss.py, in this repository.
CPU only, parallel. Output: cache/<dataset>_nss.npz  (names, feats)

  python nss_cache.py --dataset tid2013 --img_root datasets/tid2013 --workers 16
"""
import argparse, os, time, numpy as np, pandas as pd
from multiprocessing import Pool
from extract_nss import extract_mvg_features


def index_images(root, names):
    want, found = set(names), {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f in want:
                assert f not in found, f"duplicate image name {f}"
                found[f] = os.path.join(dp, f)
    missing = want - set(found)
    assert not missing, f"{len(missing)} images not found, e.g. {list(missing)[:3]}"
    return found

def work(path):
    try:
        return extract_mvg_features(path).astype(np.float32)
    except Exception as e:
        print(f"FAILED {path}: {e}", flush=True)
        return None

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count()))
    a = ap.parse_args()

    names = pd.read_csv(f"manifests/{a.dataset}.csv").image.astype(str).tolist()
    paths = index_images(a.img_root, names)
    t0, feats = time.time(), []
    with Pool(a.workers) as pool:
        for k, f in enumerate(pool.imap(work, [paths[n] for n in names], chunksize=8)):
            feats.append(f)
            if k % 500 == 0:
                print(f"  {k}/{len(names)}  {time.time() - t0:.0f}s", flush=True)
    bad = [n for n, f in zip(names, feats) if f is None]
    assert not bad, f"{len(bad)} images failed, e.g. {bad[:3]}"
    X = np.stack(feats)
    assert X.shape[1] == 138, X.shape
    os.makedirs("cache", exist_ok=True)
    np.savez(f"cache/{a.dataset}_nss.npz", names=np.array(names), feats=X)
    print(f"cache/{a.dataset}_nss.npz: {X.shape}  ({time.time() - t0:.0f}s)")
