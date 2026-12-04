#!/usr/bin/env python
"""Reviewer 3, point 5: training time, GPU memory, inference speed and storage for
every configuration, measured on ONE node in ONE process so the numbers are comparable.

The timings scattered through results/*.json came from different nodes and are not
comparable with each other. This script replaces them.

  python bench_speed.py --img_root datasets/koniq10k --n 256
writes results_bench/bench.json and prints a table.
"""
import argparse, gc, json, os, time, glob
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import AutoModel, AutoImageProcessor
from peft import LoraConfig, get_peft_model

BACKBONES = {"siglip": "google/siglip-so400m-patch14-384",
             "siglip2": "google/siglip2-so400m-patch16-512"}

def make_head(d):
    return nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.1),
                         nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))

class DS(Dataset):
    def __init__(self, paths, proc, crops):
        self.p, self.proc, self.crops = paths, proc, crops
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        im = Image.open(self.p[i]).convert("RGB")
        if self.crops == 1:
            return self.proc(images=im, return_tensors="pt")["pixel_values"][0]
        w, h = im.size
        s = self.proc.size["height"] if isinstance(self.proc.size, dict) else 384
        boxes = [(0, 0, s, s), (w-s, 0, w, s), (0, h-s, s, h), (w-s, h-s, w, h),
                 ((w-s)//2, (h-s)//2, (w-s)//2+s, (h-s)//2+s)]
        ims = [im.crop(b) if w >= s and h >= s else im for b in boxes]
        return self.proc(images=ims, return_tensors="pt")["pixel_values"]

def build(backbone, mode, rank=8, targets=("q_proj", "v_proj")):
    full = AutoModel.from_pretrained(BACKBONES[backbone])
    sig = full.vision_model if hasattr(full, "vision_model") else full
    n_bb = sum(p.numel() for p in sig.parameters())
    if mode == "frozen":
        for p in sig.parameters(): p.requires_grad = False
    else:
        # lora_adapt_v3.py enables gradient checkpointing whenever the backbone
        # trains. Without it the measured memory describes a configuration we
        # never train (12.6 GB instead of 3.6 GB for LoRA r=8).
        gc_kw = {"use_reentrant": False}
        tgt = sig if hasattr(sig, "gradient_checkpointing_enable") else full
        tgt.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kw)
        if mode != "full_ft":
            sig = get_peft_model(sig, LoraConfig(r=rank, lora_alpha=2*rank,
                                target_modules=list(targets), lora_dropout=0.05, bias="none"))
    del full
    gc.collect()
    return sig, n_bb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--n", type=int, default=256, help="images used for each measurement")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default="results_bench/bench.json")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "run this on a GPU node"
    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)

    paths = []
    for dp, _, fs in os.walk(a.img_root):
        for f in fs:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                paths.append(os.path.join(dp, f))
    paths = sorted(paths)[:a.n]
    assert len(paths) >= a.batch_size, f"only {len(paths)} images under {a.img_root}"
    print(f"GPU {gpu} | {len(paths)} images | batch {a.batch_size}", flush=True)

    # (name, backbone, mode, crops, batch divisor) -- the divisor keeps each
    # configuration inside a 24 GB card; the per-image rates stay comparable and the
    # batch actually used is recorded alongside every measurement.
    CONFIGS = [
        ("SigLIP frozen",        "siglip",  "frozen",  1, 1),
        ("SigLIP LoRA r8",       "siglip",  "lora",    1, 1),
        ("SigLIP LoRA r8, 5crop","siglip",  "lora",    5, 4),
        ("SigLIP full fine-tune","siglip",  "full_ft", 1, 2),
        ("SigLIP2 LoRA r8",      "siglip2", "lora",    1, 2),
    ]
    out = {"gpu": gpu, "n_images": len(paths), "batch_size": a.batch_size,
           "gradient_checkpointing": "enabled whenever the backbone trains, as in training",
           "configs": {}}

    for name, bb, mode, crops, div in CONFIGS:
        bs = max(1, a.batch_size // div)
        print(f"\n--- {name} (batch {bs}) ---", flush=True)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        proc = AutoImageProcessor.from_pretrained(BACKBONES[bb])
        sig, n_bb = build(bb, mode)
        sig = sig.to(dev)
        d = sig.config.hidden_size if hasattr(sig, "config") else \
            sig.base_model.model.config.hidden_size
        head = make_head(d).to(dev)
        trainable = sum(p.numel() for p in sig.parameters() if p.requires_grad)
        n_head = sum(p.numel() for p in head.parameters())
        dl = DataLoader(DS(paths, proc, crops), batch_size=bs,
                        shuffle=False, num_workers=2, pin_memory=True)

        # ---- training throughput: forward + backward
        opt = torch.optim.AdamW([{"params": list(head.parameters()), "lr": 5e-4}] +
                                ([{"params": [p for p in sig.parameters() if p.requires_grad],
                                   "lr": 1e-5 if mode == "full_ft" else 1e-4}]
                                 if trainable else []), weight_decay=1e-4)
        sig.train(); head.train()
        scaler = torch.amp.GradScaler("cuda")
        WARMUP = 4                       # batches discarded before timing starts
        seen, t0, steps = 0, None, 0
        for px in dl:
            px = px.to(dev, non_blocking=True)
            b = px.shape[0]
            if px.dim() == 5:
                px = px.flatten(0, 1)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                f = sig(pixel_values=px).pooler_output.float()
                if crops > 1:
                    f = f.view(b, crops, -1).mean(1)
                loss = head(f).squeeze(-1).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            steps += 1
            if steps == WARMUP:                  # warmup done
                torch.cuda.synchronize(); t0 = time.time(); seen = 0
            elif steps > WARMUP:
                seen += b
            if steps >= WARMUP + 8:
                break
        torch.cuda.synchronize()
        train_ips = seen / (time.time() - t0) if t0 and seen else float("nan")
        train_mem = torch.cuda.max_memory_allocated() / 2**30

        # ---- inference throughput, adapters merged where applicable
        if mode == "lora" and hasattr(sig, "merge_and_unload"):
            sig = sig.merge_and_unload()
            merged = True
        else:
            merged = False
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        sig.eval(); head.eval()
        # untimed warmup pass: the first configuration measured would otherwise
        # absorb one-off CUDA autotuning and look slower than identical graphs
        with torch.no_grad():
            for w, px in enumerate(dl):
                px = px.to(dev, non_blocking=True)
                if px.dim() == 5: px = px.flatten(0, 1)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    sig(pixel_values=px)
                if w >= 3: break
        torch.cuda.synchronize()
        seen, t0, steps = 0, None, 0
        with torch.no_grad():
            for px in dl:
                px = px.to(dev, non_blocking=True)
                b = px.shape[0]
                if px.dim() == 5:
                    px = px.flatten(0, 1)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    f = sig(pixel_values=px).pooler_output.float()
                    if crops > 1:
                        f = f.view(b, crops, -1).mean(1)
                    head(f)
                steps += 1
                if steps == 2:
                    torch.cuda.synchronize(); t0 = time.time(); seen = 0
                elif steps > 2:
                    seen += b
        torch.cuda.synchronize()
        inf_ips = seen / (time.time() - t0) if t0 and seen else float("nan")
        inf_mem = torch.cuda.max_memory_allocated() / 2**30

        # ---- storage: what must be stored PER TASK
        if mode == "lora":
            store_mb = trainable * 4 / 2**20          # adapter weights only
        elif mode == "full_ft":
            store_mb = n_bb * 4 / 2**20               # a whole backbone copy
        else:
            store_mb = 0.0                            # frozen: nothing but the head
        store_mb += n_head * 4 / 2**20                # the head is stored either way

        out["configs"][name] = dict(
            backbone=bb, mode=mode, crops=crops, batch_size=bs, merged_for_inference=merged,
            trainable_backbone=trainable, head_params=n_head, backbone_params=n_bb,
            trainable_pct=100.0 * trainable / max(1, n_bb),
            train_images_per_sec=train_ips, train_peak_gb=train_mem,
            infer_images_per_sec=inf_ips, infer_peak_gb=inf_mem,
            storage_per_task_mb=store_mb)
        print(f"  train {train_ips:7.1f} img/s  {train_mem:5.2f} GB | "
              f"infer {inf_ips:7.1f} img/s  {inf_mem:5.2f} GB | "
              f"store {store_mb:8.2f} MB | trainable {trainable:,} "
              f"({100.0*trainable/max(1,n_bb):.3f}%)", flush=True)
        del sig, head, opt, dl
        if "_full" in dir(): del _full
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\n=== all measured on {gpu} in one process ===")
    print(f"{'configuration':<24}{'batch':>6}{'train img/s':>12}{'train GB':>10}"
          f"{'infer img/s':>12}{'infer GB':>10}{'store MB':>10}{'trainable %':>12}")
    for k, v in out["configs"].items():
        print(f"{k:<24}{v['batch_size']:>6}{v['train_images_per_sec']:>12.1f}{v['train_peak_gb']:>10.2f}"
              f"{v['infer_images_per_sec']:>12.1f}{v['infer_peak_gb']:>10.2f}"
              f"{v['storage_per_task_mb']:>10.2f}{v['trainable_pct']:>12.3f}")
    print(f"\nwrote {a.out}")

if __name__ == "__main__":
    main()
