"""
extract_cache.py  --  one pass per dataset, frozen embeddings for every manifest image.

  --which siglip : same forward as lora_adapt_v2.py frozen path (pooler_output,
                   L2-normalized per crop, averaged). Use with --frozen --siglip_cache.
  --which cliph  : OpenCLIP ViT-H-14 (laion2b_s32b_b79k), five-crop as in the paper.

Output: cache/<dataset>_<which>.npz with arrays `names`, `feats`.
Example:
  python extract_cache.py --dataset tid2013 --img_root /kaggle/input/.../tid2013 --which siglip
  python extract_cache.py --dataset tid2013 --img_root /kaggle/input/.../tid2013 --which cliph --crops 5
"""
import argparse, os, numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

BACKBONES = {"siglip":  "google/siglip-so400m-patch14-384",      # SigLIP-SO400M, 384px
             "siglip2": "google/siglip2-so400m-patch16-512"}     # SigLIP2-SO400M, 512px
SIGLIP_CKPT = BACKBONES["siglip"]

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

def five_crops(img, frac=0.85):
    W, H = img.size; s = int(frac * min(W, H))
    boxes = [((W - s) // 2, (H - s) // 2), (0, 0), (W - s, 0), (0, H - s), (W - s, H - s)]
    return [img.crop((x, y, x + s, y + s)) for x, y in boxes]

class DS(Dataset):
    def __init__(self, names, paths, tf, crops): self.n, self.p, self.tf, self.c = names, paths, tf, crops
    def __len__(self): return len(self.n)
    def __getitem__(self, k):
        img = Image.open(self.p[self.n[k]]).convert("RGB")
        ims = five_crops(img) if self.c == 5 else [img]
        return torch.stack([self.tf(im) for im in ims])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--which", choices=["siglip", "siglip2", "cliph"], required=True)
    ap.add_argument("--crops", type=int, choices=[1, 5], default=1)
    ap.add_argument("--manifest_dir", default="manifests")
    ap.add_argument("--out_dir", default="cache")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--fp32", action="store_true", help="disable fp16 autocast (use on GTX 1080Ti)")
    a = ap.parse_args()
    dev = "cuda"

    names = pd.read_csv(os.path.join(a.manifest_dir, f"{a.dataset}.csv")).image.tolist()
    paths = index_images(a.img_root, names)

    if a.which in BACKBONES:
        from transformers import AutoModel, AutoImageProcessor
        ckpt = BACKBONES[a.which]
        proc = AutoImageProcessor.from_pretrained(ckpt)
        tf = lambda im: proc(images=im, return_tensors="pt")["pixel_values"][0]
        full = AutoModel.from_pretrained(ckpt)
        model = (full.vision_model if hasattr(full, "vision_model") else full).to(dev).eval()
        print(f"  backbone {a.which} ({ckpt}) hidden_size={model.config.hidden_size}", flush=True)
        enc = lambda x: model(pixel_values=x).pooler_output
    else:
        import open_clip
        model, _, tf = open_clip.create_model_and_transforms("ViT-H-14", pretrained="laion2b_s32b_b79k")
        model = model.to(dev).eval()
        enc = lambda x: model.encode_image(x)

    dl = DataLoader(DS(names, paths, tf, a.crops), batch_size=a.batch_size, num_workers=2)
    feats = []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=not a.fp32):
        for i, px in enumerate(dl):
            B, C = px.shape[:2]
            f = enc(px.flatten(0, 1).to(dev)).float().view(B, C, -1)
            feats.append((f / f.norm(dim=-1, keepdim=True)).mean(1).cpu().numpy())
            if i % 50 == 0: print(f"  {i * a.batch_size}/{len(names)}", flush=True)
    feats = np.concatenate(feats).astype(np.float32)
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"{a.dataset}_{a.which}.npz")
    np.savez(out, names=np.array(names), feats=feats)
    print(f"{out}: {feats.shape}")

if __name__ == "__main__":
    main()
