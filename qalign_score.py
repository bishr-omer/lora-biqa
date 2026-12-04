"""
qalign_score.py  --  zero-shot OneAlign (Q-Align, ICML 2024) quality scores for every image of a dataset.
Run in the Q-Align environment ($DATA/env_qa, transformers==4.36.1). No training: the score of an
image does not depend on the split, so each dataset is scored once and splits are evaluated later.
Output: cache/<dataset>_onealign.npz  (names, feats = score in [1, 5], higher = better)

  python qalign_score.py --dataset csiq --img_root datasets/csiq --limit 40     # smoke test
  python qalign_score.py --dataset csiq --img_root datasets/csiq
"""
import argparse, os, time, numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoModelForCausalLM

RESIZE = {"koniq10k": (512, 384)}      # same input size the baselines use for KonIQ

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

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--img_root", required=True)
ap.add_argument("--manifest_dir", default="manifests")
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="score only the first N images (smoke test)")
a = ap.parse_args()

names = pd.read_csv(os.path.join(a.manifest_dir, f"{a.dataset}.csv")).image.astype(str).tolist()
if a.limit: names = names[:a.limit]
paths = index_images(a.img_root, names)

model = AutoModelForCausalLM.from_pretrained("q-future/one-align", trust_remote_code=True,
                                             attn_implementation="eager", torch_dtype=torch.float16,
                                             device_map="auto")
model.eval()
scores, t0 = [], time.time()
with torch.no_grad():
    for i in range(0, len(names), a.batch_size):
        ims = []
        for n in names[i:i + a.batch_size]:
            im = Image.open(paths[n]).convert("RGB")
            if a.dataset in RESIZE: im = im.resize(RESIZE[a.dataset], Image.BICUBIC)
            ims.append(im)
        s = model.score(ims, task_="quality", input_="image")
        scores.extend(torch.as_tensor(s).float().view(-1).cpu().tolist())
        if (i // a.batch_size) % 50 == 0:
            print(f"  {i + len(ims)}/{len(names)}  {time.time() - t0:.0f}s", flush=True)
X = np.array(scores, dtype=np.float32)
assert len(X) == len(names)
os.makedirs("cache", exist_ok=True)
out = f"cache/{a.dataset}_onealign{'_test' if a.limit else ''}.npz"
np.savez(out, names=np.array(names), feats=X)
print(f"{out}: {X.shape}  range [{X.min():.2f}, {X.max():.2f}]  ({time.time() - t0:.0f}s)")
