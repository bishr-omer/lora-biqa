# Parameter-Efficient Adaptation of Vision-Language Backbones for Blind Image Quality Assessment under Content-Disjoint Evaluation

Code for the paper, under revision at *Signal Processing: Image Communication*
(IMAGE-D-26-01459).

Project page: <https://bishr-omer.github.io/lora-biqa/>

**Bishr Omer Adam, Xu Li**, Northwestern Polytechnical University, Xi'an, China

---

## What this repository is for

Two questions, answered on the same folds.

**Does the splitting protocol change conclusions, or only scores?** Synthetic
IQA databases apply many distortions to a small set of pristine references, so a
random split over images puts distorted versions of one reference on both sides.
We call that *content overlap*. Splitting by reference instead removes it, a
condition we call *content-disjoint evaluation*. It changes the ranking, not just
the numbers.

**How much does adapting a frozen vision-language backbone buy, and at what
cost?** Low-rank adaptation of 0.23% of a frozen SigLIP backbone ranks first on
all six databases. Full fine-tuning of the same backbone does not improve on it
while training 430 times more parameters and storing 250 times more per
database.

## Main result

Reference-level (content-disjoint) SROCC, mean ± standard deviation over
grouped *K*-fold cross-validation. `K` is 10 on the two smallest databases and 5
on the rest.

| Database  | Frozen SigLIP | + LoRA (0.23%) |      Δ | K  |
|-----------|---------------|----------------|--------|----|
| TID2013   | 0.766 ± 0.068 | 0.853 ± 0.056  | +0.087 | 10 |
| CSIQ      | 0.861 ± 0.042 | 0.922 ± 0.039  | +0.060 | 10 |
| KADID-10k | 0.854 ± 0.019 | 0.926 ± 0.011  | +0.072 |  5 |
| PIPAL     | 0.555 ± 0.034 | 0.671 ± 0.030  | +0.116 |  5 |
| LIVE-itW  | 0.785 ± 0.017 | 0.896 ± 0.013  | +0.111 |  5 |
| KonIQ-10k | 0.883 ± 0.007 | 0.950 ± 0.002  | +0.068 |  5 |

Differences are computed from the unrounded per-fold means, so they may differ
by 0.001 from subtracting the rounded values.

The adapted model has the higher mean in all 30 pairwise comparisons against
five retrained published baselines (sign test, p = 1.9e-9).

## The protocol finding

Image-level scores exceed reference-level scores by **0.040 to 0.244** SROCC
across seven trained methods. The three training-free metrics, which are never
fitted to a fold and so assign each image the same score under either protocol,
differ by **−0.010 to −0.000**, with every confidence interval covering zero and
p ≥ 0.52. Shared reference content is therefore the cause, not harder test sets.

The ranking moves with it. Under image-level splitting StairIQA places first on
three of the four synthetic databases; under reference-level splitting on the
same folds it falls to sixth of seven on TID2013. Spearman correlation between
the two protocol orderings is +0.286 on TID2013, +0.536 on CSIQ, +0.857 on
KADID-10k and +0.893 on PIPAL.

## Cost

Measured in one process on a single NVIDIA RTX 3090.

|                     | Train (img/s) | Infer (img/s) | Peak train mem | Storage / database |
|---------------------|---------------|---------------|----------------|--------------------|
| Frozen head         |          40.3 |          52.5 |            n/a |            0.72 MB |
| LoRA (r=8)          |          17.4 |          49.3 |         3.62 GB |           6.55 MB |
| Full fine-tuning    |           n/a |          50.2 |         8.06 GB |         1636.3 MB |

Adaptation is free at inference, because the low-rank update merges into the
frozen weights and the three become the same computation graph. Gradient
checkpointing brings training memory from 12.63 GB to 3.62 GB, which is what
lets the backbone be adapted on one 24 GB card.

## Two negative results, reported in full

- A natural-scene-statistics descriptor and a second frozen encoder (CLIP-H)
  raise accuracy on five of six databases **while the backbone is frozen**, and
  contribute nothing once it is adapted. The adapted backbone alone beats the
  full multi-stream configuration on all six databases. Those streams are not
  part of the method.
- Frozen feature quality does not predict adapted performance. SigLIP has the
  better frozen features on five of six databases, yet after adaptation SigLIP
  and SigLIP2 converge to within 0.024 everywhere and the ordering partly
  reverses.

## Setup

```bash
git clone https://github.com/bishr-omer/lora-biqa
cd lora-biqa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested on Python 3.10, CUDA 12.1, one NVIDIA RTX 3090.

## Reproducing the results

`$PROJ` is the project root. It must contain `datasets/<name>/` for each
database, in any internal layout.

```bash
export PROJ=/path/to/biqa-revision
```

**1. Manifests and folds.** No arguments; fold counts come from `PLAN` and `K`
inside the script and match Table 2 of the paper. Reference disjointness
between the training and test partitions is asserted at run time for every
fold.

```bash
python make_splits.py
# -> $PROJ/manifests/<name>.csv
# -> $PROJ/splits/<name>_ref.json  and  <name>_img.json
```

**2. Caches.** Frozen embeddings are computed once per database and reused
across folds. The NSS descriptors are needed only for the multi-stream
ablation of Section 5.3.

```bash
python extract_cache.py --dataset koniq10k --img_root $PROJ/datasets/koniq10k --which siglip
python nss_cache.py     --dataset koniq10k --img_root $PROJ/datasets/koniq10k
```

**3. Train and evaluate, one fold per call.** `--split_idx` selects the fold;
loop over the `K` of Table 2.

> `--model` defaults to `full`, the multi-stream configuration the paper
> **rejects**. The method of the paper is `--model siglip`.

```bash
SPLIT=$PROJ/splits/koniq10k_ref.json
ROOT=$PROJ/datasets/koniq10k

for f in 0 1 2 3 4; do
  # frozen head on cached embeddings, 80 epochs, constant learning rate
  python lora_adapt_v3.py --dataset koniq10k --img_root $ROOT \
      --split_file $SPLIT --split_idx $f --model siglip --frozen \
      --siglip_cache cache/koniq10k_siglip.npz --epochs 80

  # LoRA r=8 on q_proj,v_proj; 6 epochs; head 5e-4, adapters 1e-4, both constant
  python lora_adapt_v3.py --dataset koniq10k --img_root $ROOT \
      --split_file $SPLIT --split_idx $f --model siglip \
      --rank 8 --targets q_proj,v_proj --epochs 6

  # full fine-tuning: same settings, backbone learning rate 1e-5
  python lora_adapt_v3.py --dataset koniq10k --img_root $ROOT \
      --split_file $SPLIT --split_idx $f --model siglip --full_ft
done
```

Other configurations use the same script: `--peft dora|adalora` for the adapter
variants, `--rank` for the rank sweep, `--crops 5` for five-crop pooling,
`--loss` for the loss ablation, `--backbone siglip2` for the second backbone,
and `--model full --streams nss,cliph` for the multi-stream configuration.

Every learned method selects its epoch on the validation partition and reads
the test partition once, at that epoch. No script reports a best-over-epochs
test score.

**4. Baselines.** `train_baseline.py` takes the networks and training
configurations packaged by IQA-PyTorch; `train_stairiqa.py` uses the authors'
released code, whose location is given by `--repo`.

```bash
python train_baseline.py --method dbcnn --dataset koniq10k --img_root $ROOT \
    --split_file $SPLIT --split_idx 0
python train_stairiqa.py --dataset koniq10k --img_root $ROOT \
    --split_file $SPLIT --split_idx 0 --repo /path/to/StairIQA
python eval_nrfree.py    --dataset koniq10k --img_root $ROOT --method brisque
python qalign_score.py   --dataset koniq10k --img_root $ROOT
```

**5. Statistics, cost and outputs.**

```bash
python stats_tests.py        # corrected resampled t-test, Holm, sign tests
python abl_summary.py        # the 22 ablation comparisons
python compare_backbones.py  # SigLIP against SigLIP2
python bench_speed.py --img_root $ROOT   # throughput, memory, storage
python final_tables.py       # Tables 3 to 10; warns on any missing fold
python dump_figdata.py       # then: cd figures && python fig_protocol.py ...
```

`final_tables.py` prints a `missing folds` line for any cell that is not
complete, so an incomplete run cannot quietly become a published mean.

## Repository layout

| File | Purpose |
|------|---------|
| `make_splits.py` | Manifests and grouped *K*-fold folds over reference images |
| `extract_cache.py` | Cache frozen backbone embeddings |
| `nss_cache.py` | NSS descriptors, used only by the Section 5.3 ablation |
| `extract_nss.py` | The 138-d NSS descriptor itself; imported by `nss_cache.py` |
| `lora_adapt_v3.py` | Frozen, LoRA, DoRA, AdaLoRA and full fine-tuning |
| `train_baseline.py` | DBCNN, HyperIQA, TOPIQ, CLIP-IQA+ via IQA-PyTorch |
| `train_stairiqa.py` | StairIQA, authors' released code |
| `eval_nrfree.py` | BRISQUE, NIQE, IL-NIQE via IQA-PyTorch |
| `nrfree_summary.py` | Summarizes the training-free results |
| `qalign_score.py`, `qalign_summary.py` | OneAlign zero-shot evaluation |
| `bench_speed.py` | Throughput, peak memory and per-database storage |
| `stats_tests.py` | Corrected resampled *t*-test, Holm adjustment, sign tests |
| `compare_backbones.py` | SigLIP against SigLIP2 |
| `abl_summary.py` | The 22 ablation comparisons |
| `final_tables.py` | Every table from one pinned configuration |
| `dump_figdata.py` | Writes the numbers the figure scripts read |
| `figures/` | Figure generators, plus the figures as published |

`figures/figdata.py` holds the pinned per-database numbers and
`figures/style.py` the shared plotting style. `figures/fig_protocol.py` plots
from those pinned numbers, which is how the paper's figures were made;
`figures/fig_protocol_from_results.py` regenerates the same figure from the raw
run outputs instead.

## Datasets

None are redistributed here. Each is available from its original source.

| Database | Source |
|----------|--------|
| KonIQ-10k | <https://database.mmsp-kn.de/koniq-10k-database.html> |
| KADID-10k | <http://database.mmsp-kn.de/kadid-10k-database.html> |
| TID2013 | <https://www.ponomarenko.info/tid2013.htm> |
| LIVE-itW | <https://live.ece.utexas.edu/research/ChallengeDB/index.html> |
| CSIQ | <https://s2.smu.edu/~eclarson/csiq.html> |
| PIPAL | <https://github.com/HaomingCai/PIPAL-dataset> |

## Citation

```bibtex
@article{adam2026peft,
  title   = {Parameter-Efficient Adaptation of Vision-Language Backbones for
             Blind Image Quality Assessment under Content-Disjoint Evaluation},
  author  = {Adam, Bishr Omer and Li, Xu},
  journal = {Signal Processing: Image Communication},
  note    = {Under revision},
  year    = {2026}
}
```

## Acknowledgements

Baseline networks and training configurations come from
[IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch). Backbone weights come
from [OpenCLIP](https://github.com/mlfoundations/open_clip). We acknowledge the
support of GPU cluster built by MCC Lab of Information Science and Technology
Institution, USTC.

## License

MIT, see `LICENSE`.
