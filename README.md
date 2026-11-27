# DP-SAM: A Controlled Empirical Study of SAM-PEFT for Industrial Surface Defect Segmentation

Code and per-run results for the manuscript

> **How Much of the SAM Deficit Is Evaluation Protocol? A Reporting Checklist and a Deployment Decision Rule from a Controlled Decomposition in Industrial Surface Defect Segmentation**
> Xiaowei Zhao (Guangxi Technological College of Machinery and Electricity)

This repository is **not** a state-of-the-art submission. It is the complete experimental
apparatus behind a controlled empirical study that asks whether parameter-efficient
fine-tuning (PEFT) of the Segment Anything Model actually pays off for industrial surface
defect segmentation, when compared against fully trained task-specific networks **under an
identical protocol** (same split, augmentation, loss, epoch budget, and hardware).

The headline finding is negative, and we consider that the contribution:

| Finding | Evidence |
|---|---|
| LoRA dominates every other component | +34.93 mIoU, 72% of the total gain, 0.32 M trainable params |
| The learned prompt generator is **conditional**, not harmful | −6.50 mIoU on SAM's native decoder, but **+2.04** once a gated decoder is present (leave-one-out control, config G) |
| DP-SAM trails a fully trained DeepLabV3-ResNet50 | −6.76 (NEU-Seg), −8.34 (Magnetic-Tile), −12.92 (GC10-DET) mIoU |
| The gap **widens** as labels get scarcer | −21.1 mIoU at 5% labeling — the opposite of the expected SAM-prior advantage |
| Seed noise is 17× smaller than the gap | DP-SAM 75.63 ± 0.38 vs DeepLabV3 82.13 ± 0.003 |

---

## 1. Repository layout

```
DP-SAM/
├── configs/default.py                 # Every hyperparameter, incl. ablation variants A–G
├── dpsam/                             # Method implementation (4 281 lines)
│   ├── models/
│   │   ├── dp_sam.py                  #   top-level assembly (Fig. 1)
│   │   ├── input_adapter.py           #   1→3 channel adapter
│   │   ├── lora.py                    #   depth-decaying LoRA, injected into W_q/W_v/W_k/W_o
│   │   ├── dpg.py                     #   dynamic prompt generator
│   │   ├── msg_decoder.py             #   multi-scale gated decoder
│   │   ├── clahe.py, layers.py        #   preprocessing / shared blocks
│   │   └── sam/                       #   SAM ViT-B encoder + prompt encoder re-implementation
│   ├── losses/                        # focal / dice / tversky / boundary / composite
│   ├── metrics/seg_metrics.py         # mIoU, mPA, Dice, BIoU, HD95
│   ├── data/                          # datasets.py, augment.py
│   ├── engine/                        # trainer.py (incl. EMA), evaluator.py
│   └── utils/                         # accel, checkpoint, geometry, misc, seed, visualize
├── tools/
│   ├── train.py, predict.py, smoke_test.py           # core entry points
│   ├── prepare_datasets.py                           # dataset preparation
│   ├── quick_train_test.py, run_experiments.py       # legacy experiment drivers
│   ├── phase1_baseline.py … phase4_inclusion.py      # phase-wise optimisation runs (record)
│   └── paper/                                        # everything that produced the manuscript
│       ├── baseline_models.py         # U-Net / FCN / DeepLabV3 / SegFormer / LR-ASPP wrappers
│       ├── run_generic.py             # universal train+eval driver with --overrides
│       ├── run_all.py                 # 24-run orchestrator (resumable, fault-tolerant)
│       ├── run_e7.py                  # label-efficiency sweep
│       ├── stats.py, make_tables.py   # statistics and table generation
│       ├── figures_v2.py              # Fig. 1–4, 6
│       ├── make_qualitative.py        # Fig. 5 (auto-selected failure cases)
│       ├── render_math.py, md2docx.py # typesetting
│       └── verify_manuscript.py       # checks every table number against result.json
├── results/                           # 65 result.json + INDEX.csv (275 KB) — all reported numbers
├── requirements.txt
├── LICENSE                            # MIT
└── .gitignore
```

Everything under `data/`, `weights/` and `outputs/` is **excluded** from version control
(see `.gitignore`): 2.4 GB of datasets, 358 MB of SAM weights, and 19 GB of checkpoints.

---

## 2. Environment

```bash
conda create -n dpsam python=3.10
conda activate dpsam
pip install -r requirements.txt
```

Verified configuration: Python 3.10, PyTorch 2.5.1, CUDA 12.1, single RTX 4070 (8 GB).
On Windows, `num_workers` must stay at 0 to avoid dataloader deadlock; `run_generic.py`
already sets this.

SAM ViT-B weights (`sam_vit_b_01ec64.pth`, Apache-2.0, not redistributed here) go to
`weights/`. Download from <https://github.com/facebookresearch/segment-anything>.

Datasets (not redistributed): NEU-Seg, Magnetic-Tile (MT-Defect), GC10-DET. Place them
under `data/<Name>/` or point `prepare_datasets.py` at your own copies. Sources:

| Dataset | Original release | Notes |
|---|---|---|
| NEU-Seg | <https://github.com/DHW-Master/NEU_Seg> | 4,470 images, 200x200 px, pixel-level masks |
| Magnetic-Tile | <https://github.com/abin24/Magnetic-tile-defect-datasets.> | note the trailing dot in the repository name |
| GC10-DET | <https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets> | box annotations only; box-derived masks are generated by `prepare_datasets.py` |

---

## 3. Reproducing the numbers

Each run is one command. The protocol is fixed across models; only `--model` changes.

```bash
# DP-SAM on NEU-Seg (12 epochs, the main-comparison protocol)
python tools/paper/run_generic.py --model dpsam --dataset NEU-Seg \
    --epochs 12 --batch-size 8 --out outputs/paper/E2_baseline/dpsam

# A fully trained baseline under the identical protocol
python tools/paper/run_generic.py --model deeplabv3_r50 --dataset NEU-Seg \
    --epochs 12 --batch-size 8 --out outputs/paper/E2_baseline/deeplabv3_r50

# Component ablation, cumulative configs A–F plus leave-one-out control G
python tools/paper/run_generic.py --model dpsam --variant G --dataset NEU-Seg \
    --epochs 8 --batch-size 8 --out outputs/paper/E4_ablation/G

# Label efficiency: 5% of the training set
python tools/paper/run_generic.py --model dpsam --dataset NEU-Seg --epochs 12 \
    --overrides "data.fewshot_ratio=0.05" --out outputs/paper/E7_label_efficient/dpsam_5

# Whole queue, resumable, fault-tolerant
python tools/paper/run_all.py            # add --dry-run to print the plan first
```

Then regenerate the tables and figures, and re-check the manuscript:

```bash
python tools/paper/make_tables.py        # outputs/paper/tables/all_tables.md
python tools/paper/figures_v2.py         # Fig. 1–4, 6
python tools/paper/make_qualitative.py   # Fig. 5
python tools/paper/verify_manuscript.py  # 117 assertions, tolerant to ±0.02
```

`verify_manuscript.py` is worth keeping in your own projects: it parses the Markdown tables
straight out of the manuscript and re-derives every reported value — including each Δ in the
ablation table, recomputed as *this row minus the previous row* — from `result.json`. A table
that fails to match raises an error instead of silently reporting success.

### 3.1 Controlled re-runs: one variable at a time

Everything in Sections 5.8, 5.10 and Appendix A of the manuscript is a *controlled contrast*:
a reference run is replayed with exactly one setting changed. Do **not** build these by
hand-writing command lines — an earlier attempt did, and silently introduced seven confounds
(LoRA rank 16→32, rotation 15°→30°, brightness 0.2→0.3, workers 0→4 among them), which
invalidated the comparison and had to be discarded. `run_controlled.py` exists to make that
mistake impossible: it replays the reference run's full `args` from disk, applies only the
named offset, and writes `_controlled_diff.json` proving nothing else moved.

```bash
# SoftIoU at lambda = 0.5, everything else identical to the E2 baseline
python tools/run_controlled.py \
    --ref outputs/paper/E2_baseline/dpsam/run_config.json \
    --set loss.lam_softiou=0.5 \
    --out outputs/paper/C_softiou0.5

# Second and third seeds for the seed-variance calibration (Section 5.8)
python tools/run_controlled.py --ref outputs/paper/E2_baseline/dpsam/run_config.json \
    --set train.seed=0 --out outputs/paper/E2_seed0
python tools/run_controlled.py --ref outputs/paper/E2_baseline/dpsam/run_config.json \
    --set train.seed=1 --out outputs/paper/E2_seed1

# Summarise mean +/- sd and express each delta in units of the measured seed sd
python tools/summarize_controlled.py
```

Offsets are dot-paths into the config; multiple offsets are comma-separated (values may not
themselves contain a comma). `_controlled_diff.json` in each output directory is the audit
trail — parameter counts, AMP setting and every other resolved argument are compared against
the reference, and any unintended difference is a bug in the driver, not in the result.

### 3.2 The training-free scans (Sections 5.10, 5.11)

These require no training. `eval_corrupt.py` loads one checkpoint and sweeps every strength
of one operator in a single process, writing per-image records so that the aggregate and the
per-image picture can be compared — which is how Table 24 shows that the aggregate optimum
at $a = 2$ is carried by a minority of large defects.

```bash
# Unsharp-mask sweep on one checkpoint, full strength curve, per-image records
python tools/eval_corrupt.py --model dpsam --dataset NEU-Seg \
    --ckpt outputs/paper/E2_baseline/dpsam/best.pth \
    --corrupt unsharp --level all --per-image \
    --save-dir outputs/paper/X4_unsharp/neu_dpsam_s42

# Per-image audit: paired t-tests, class-wise deltas, fraction of images improved
python tools/analyze_x4_table24.py

# Inference cost for all seven models -> Table 25
python tools/efficiency_table.py --sam-ckpt weights/sam_vit_b_01ec64.pth \
    --image-size 256 --out outputs/paper/efficiency
```

`--level` takes a single value or `all`; it does **not** accept a comma-separated list, and
passing one silently produces a single-condition run.

---

## 4. What is in `outputs/paper/`

65 training runs and 147 training-free evaluations, each with its own `result.json`,
`run_config.json` (or `_controlled_diff.json`) and per-epoch history.

| Group | Runs | Content | Manuscript |
|---|---|---|---|
| `E1_final` | 2 | Best DP-SAM configuration, test-set metrics | §5.1 |
| `E2_baseline` | 7 | Main comparison: DP-SAM vs 6 fully trained architectures | Table 4 |
| `E3_transfer` | 4 | Cross-dataset transfer to Magnetic-Tile and GC10-DET | §5.6 |
| `E4_ablation` | 7 | Cumulative component ablation A–F + leave-one-out control G | Table 6 |
| `E5_lora` | 3 | LoRA rank / placement variants | §5.4 |
| `E6_seed` | 2 | Seed robustness | Table 18 |
| `E7_label_efficient` | 16 | Label efficiency at 5/10/25/50/100% labelling | Table 14 |
| `A3_epoch_budget` | — | Budget sensitivity at 12 vs 24 epochs | Table 5 |
| `A4_mt_budget` | — | Budget sweep on Magnetic-Tile | Table 11 |
| `A6_gc10` | — | GC10-DET protocol runs | §5.6 |
| `A7_seeds` | — | Paired-seed replication of every headline contrast | Tables 18–19 |
| `C_softiou0.5`, `X2_alpha0.5` | 2 | Two loss interventions, both null | Appendix A |
| `E2_seed0`, `E2_seed1` | 2 | Third seed, used to calibrate the noise floor at 0.498 mIoU | §3.4, §5.8 |
| `X4_unsharp` | 6 | Training-free sharpening, 3 checkpoints × 2 models × 3 datasets | Tables 22, 24 |
| `X5_family` | 7 | Same operator across all seven architectures | Table 22 |
| `X4b_unsharp_e24` | 9 | Same operator at the matched 24-epoch budget | Table 23 |
| `efficiency` | 7 | Parameters, FLOPs, latency, throughput, peak memory | Table 25 |

Because these files are included, every number in the manuscript can be audited — or
re-plotted — without retraining.

---

## 5. Scope and honest limitations

- SAM ViT-B only; ViT-L, ViT-H and SAM 2 were not tested (8 GB GPU memory).
- The frozen encoder is never partially unfrozen; that variant is listed as future work.
- FCN-8s and all GC10-DET runs used batch size 4 for memory reasons; SegFormer-B0 ran
  without AMP. Both deviations are disclosed in Section 4.4 of the manuscript.
- Sub-megabyte edge architectures (e.g. A-Net) are discussed but not benchmarked; the
  lightest model measured here is 3.22 M parameters.
- GC10-DET is replicated at a single seed. Its residual of 18.42 mIoU dwarfs any observed
  seed variation, but it carries no interval estimate.
- Latency and memory (Table 25) are single-session measurements on one laptop GPU. The
  within-table ratios travel; the absolute figures do not, and no deployment runtime
  (TensorRT or equivalent) was measured.
- Two loss interventions are reported in Appendix A because they produced no effect, not
  because they were tried and discarded quietly. An earlier λ = 1.0 run is retained in the
  log with an explanation of why it cannot be compared to anything.

---

## 6. Citation

If you use this code or the per-run results, please cite the manuscript. Bibliographic
details will be completed on publication.

```bibtex
@article{zhao2026dpsam,
  title   = {How Much of the {SAM} Deficit Is Evaluation Protocol? A Reporting
             Checklist and a Deployment Decision Rule from a Controlled
             Decomposition in Industrial Surface Defect Segmentation},
  author  = {Zhao, Xiaowei},
  journal = {Pattern Analysis and Applications},
  year    = {2026},
  note    = {under review}
}
```

## 7. Licence

MIT — see `LICENSE`. Third-party components (SAM weights, torchvision baselines, the three
benchmarks) remain under their original licences and are not redistributed here.
