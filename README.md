# Balanced Random Regrouping (BRR) for many-to-few model merging

Code for the CLIP experiments of the paper. N fine-tuned experts are merged into K merged copies per unit
(a storage budget of about K backbones). Shared grouping uses one random balanced grouping of the experts for the whole
network. **BRR-layer** draws a new balanced random grouping for every transformer layer, and **BRR-matrix** draws one
for every weight matrix. Every weight matrix is merged within its group by Task Arithmetic, TSV-M, Iso-CTS or ACE-Merging.
At inference, the task identity selects, for every unit, the merged copy of the task's group.

The repository contains:

| Path | Contents |
|---|---|
| `TASKS_V3_100.csv` | the 100 tasks: source, revision, license, split sizes, expert and zero-shot test accuracy (B/32, L/14) |
| `brr/groupings.py` | balanced random groupings: shared grouping (`D1`), BRR-layer (`D12`), BRR-matrix (`D72`) |
| `brr/operators.py` | within-group operators: TA, TSV-M, Iso-CTS, ACE-Merging |
| `brr/merge_eval.py` | merge, validation-based selection of alpha, test evaluation |
| `brr/flexmerge.py` | FlexMerge grouping baseline (greedy, complete linkage over Hugging Face modules) |
| `brr/channel_merging.py` | Channel Merging baseline (per-channel spherical K-means, its own TA-style rule) |
| `brr/common.py` | paths, task order, heads, data splits |
| `configs/` | the 90 frozen groupings of Table 1 (`arms_table1.json`), the six FlexMerge groupings, the task order |
| `datasets/` | download code, the exact split indices, zero-shot heads, the expert training script ([datasets/README.md](datasets/README.md)) |
| `scripts/` | expert download, batch reproduction, summary and storage accounting, expert check |
| `reference/` | our per-task results for the README example |

Arms are named `<backbone>_N<N>K<K>_<rule>_s<seed>`, e.g. `b32_N100K10_D72_s0`.
The rule names are those of our experiment logs: `D1` is shared grouping, `D12` is BRR-layer, `D72` is BRR-matrix,
`FM` is FlexMerge and `CM` is Channel Merging.

## 1. Environment

Tested on Linux x86_64 with Python 3.11, CUDA 12.6 and one NVIDIA GPU (A100, L40S or A6000).

```bash
conda env create -f environment.yml && conda activate brr     # or: python3.11 -m venv brr && . brr/bin/activate && pip install -r requirements.txt
# FusionBench patch: wait for non_blocking device-to-host copies before returning (outputs are otherwise unchanged)
patch -p1 -d "$(python -c 'import site; print(site.getsitepackages()[0])')" < patches/fusion_bench_cuda_sync.diff
python -m tests.test_channel_merging                           # quick self-check, prints ALL_GATES_PASS
```

Optional environment variables: `BRR_EXPERTS` (expert checkpoints, default `experts/`), `BRR_OUT` (results, default
`outputs/`), `BRR_WORKERS` (data-loader workers, default 8).

## 2. Data

We do not redistribute the datasets. Download them from their public sources at pinned revisions and verify that
the shipped split indices address the same images (about 127 GB):

```bash
cd datasets
bash code/run_prep.sh                                          # all 100 tasks (or: bash code/run_prep.sh mnist dtd)
python code/splits_tool.py verify $(cat code/tasks_all100.txt) # every split must report "identical"
cd ..
```

Details (sources, licenses, split rules, heads) are in [datasets/README.md](datasets/README.md) and
[datasets/DATASETS.md](datasets/DATASETS.md).
The splits follow the paper (App. A.1). For 81 tasks, validation is a stratified 10% holdout of the training split (seed 0).
Ten tasks use hash-based test samples. The two smallNORB tasks are split by object instance.

## 3. Expert checkpoints

All 200 experts are hosted anonymously for review on the Hugging Face Hub:

| Backbone | Repository | Pinned revision | Size |
|---|---|---|---|
| ViT-B/32 (100 experts) | [jhnb45C/clip-vit-b32-100tasks](https://huggingface.co/jhnb45C/clip-vit-b32-100tasks) | `c2f5437332f84d1a51d5857aaa757da8baa44e47` | 35.0 GB |
| ViT-L/14 (100 experts) | [jhnb45C/clip-vit-l14-100tasks](https://huggingface.co/jhnb45C/clip-vit-l14-100tasks) | `803f5aa2689e68b5dc5b9e01583549302a2cf96d` | 121.3 GB |

Each expert is the fine-tuned CLIP vision encoder (`<task>/vision_model/`, fp32 safetensors) with its `result.json`
(split sizes, zero-shot and fine-tuned accuracy, training recipe). [TASKS_V3_100.csv](TASKS_V3_100.csv) lists, for every
task, the dataset source, revision, license and split sizes, together with the expert and zero-shot test accuracy for both
backbones. For five tasks whose published validation split replaced the earlier 10% holdout (pcam, dmlab,
kitti_distance, eeg_seizure_spectrogram, person_presence), the ViT-L/14 `result.json` reports the validation size and accuracy
on the earlier holdout. Their training and test sets are identical, and merging always uses the shipped splits.

```bash
bash scripts/download_experts.sh b32            # 35 GB -> experts/clip-vit-b32-100tasks/<task>/vision_model/
bash scripts/download_experts.sh l14            # 121 GB
bash scripts/download_experts.sh b32 mnist dtd  # only some experts
python scripts/check_experts.py --bb b32 --tasks mnist dtd   # data + checkpoint check: test accuracy = published accuracy
```

## 4. Reproduce: ViT-B/32, N=100, K=10, TSV-M, seed 0

One command per grouping method. Each command builds the merged bank, evaluates the alpha grid on validation, selects
alpha, and evaluates on test:

```bash
python -m brr.merge_eval --arm b32_N100K10_D1_s0  --op tsvm --mode all     # shared grouping
python -m brr.merge_eval --arm b32_N100K10_D12_s0 --op tsvm --mode all     # BRR-layer
python -m brr.merge_eval --arm b32_N100K10_D72_s0 --op tsvm --mode all     # BRR-matrix
python scripts/summarize.py --ref reference/b32_N100K10_tsvm_seed0.json
```

Or the same three runs, spread over the listed GPUs:

```bash
GPUS="0 1 2" bash scripts/reproduce.sh b32 10 "tsvm" "D1 D12 D72" "0"
```

Expected (our runs, mean test accuracy over the 100 tasks at the selected alpha):

| Seed 0 | selected alpha | test accuracy (%) | test at alpha = 1 (%) |
|---|---|---|---|
| shared grouping (`D1`) | 1.2 | 74.12 | 73.35 |
| BRR-layer (`D12`) | 1.4 | 77.35 | 75.08 |
| BRR-matrix (`D72`) | 1.4 | 78.22 | 75.85 |

`summarize.py --ref` compares every task with our run. Its verdict is MATCH when the run selects the same alpha, no task
differs by more than 4 test images, and the macro mean agrees within 0.01 points. Small per-task differences come from
GPU type and nondeterministic kernels.

We checked this README in a fresh environment on an RTX 6000 Ada, from the expert download through the three runs.
All three runs selected the same alpha as ours and reproduced the macro means within 0.0002 points.
- Shared grouping: macro mean 74.1224 (ours 74.1224); the largest per-task difference is 12 of tissuemnist's 47,280 test
  images, so `summarize.py` reports DIFFERENT.
- BRR-layer: 77.3483 (ours 77.3481); at most 2 images on any task.
- BRR-matrix: 78.2173 (ours 78.2173); at most 3 images on any task.

Runtime and memory (one GPU, ViT-B/32, N=100, all four steps): about 1.8-2.2 hours per run on one RTX 6000 Ada with 8
data-loader workers. Building the bank takes 5-12 minutes; the rest is evaluation, which is bound by image decoding.
Peak GPU memory is about 2.1 GB.
The merged bank is written to `outputs/banks/` (about 3.5 GB for ViT-B/32 at K=10; 12 GB for ViT-L/14) and deleted at
the end unless `--keep-bank`. A ViT-L/14 run takes about 4-6 GPU-hours.

## 5. All seeds, budgets, operators and baselines

```bash
# all of Table 1 for one backbone and budget: 4 operators x {shared, BRR-layer, BRR-matrix} x 5 seeds + FlexMerge + Channel Merging
GPUS="0 1 2 3" bash scripts/reproduce.sh b32 10 "ta tsvm iso ace" "D1 D12 D72 FM CM" "0 1 2 3 4"
GPUS="0 1 2 3" bash scripts/reproduce.sh l14 20 "ta tsvm iso ace" "D1 D12 D72 FM CM" "0 1 2 3 4"
python scripts/summarize.py                         # per run, then mean +- sd over seeds; also storage in backbone copies
```

- Budgets in `configs/arms_table1.json`: K in {5, 10, 20}, seeds 0-4, both backbones. Other N and K:
  `python -m brr.groupings --bb b32 --N 50 --K 5 10 --seeds 0-2 --out configs/arms_nk.json`, then
  `python -m brr.merge_eval --arms configs/arms_nk.json --arm b32_N50K5_D72_s0 --op tsvm --mode all`
  (N < 100 uses the first N tasks of `configs/tasks.txt`).
  `python -m brr.groupings --check configs/arms_table1.json` regenerates all 90 frozen groupings from the seeds.
- Alpha grids (paper appendix, "Scale selection and candidate grids"): TSV-M {0.8, 1.0, 1.2, 1.4, 1.6, 2.0}; TA {1.0, 1.4, 1.6, 2.0, 2.5, 3.0}; Iso-CTS
  {0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0}; ACE-Merging {0.6, ..., 1.6, 2.0}; Channel Merging {0.25, 0.5, 0.75, 1.0, 1.4,
  1.6, 2.0, 2.5, 3.0}. When TA or Iso-CTS selects 3.0, the paper adds 3.5, 4.0 and 5.0 and selects again on the same
  validation data:
  `python -m brr.merge_eval ... --mode val --grid 0.6,0.8,1.0,1.2,1.4,1.6,2.0,2.5,3.0,3.5,4.0,5.0`, then `--mode select` with the
  same `--grid`, then `--mode test` (finished alphas are not re-evaluated). For Channel Merging, values below 0.25 are added
  in the same way.
- The FlexMerge groupings can be recomputed from the experts (`python -m brr.flexmerge --bb b32 --K 10 --check
  configs/arms_flexmerge.json`). TA for CLIP follows FlexMerge's convention: alpha = 1 is 1.5 times the group mean.

Expected Table 1 values (mean test accuracy over 100 tasks, %, mean over five seeds at the selected alpha):

| K | Method | B/32 TA | B/32 TSV-M | B/32 Iso-CTS | B/32 ACE | L/14 TA | L/14 TSV-M | L/14 Iso-CTS | L/14 ACE |
|---|---|---|---|---|---|---|---|---|---|
| 5 | Channel Merging | 53.55 | | | | 64.07 | | | |
| 5 | FlexMerge | 51.18 | 66.90 | 66.13 | 70.36 | 60.46 | 76.13 | 77.41 | 79.36 |
| 5 | Shared | 50.31 | 68.32 | 68.39 | 72.65 | 62.25 | 78.25 | 80.83 | 82.03 |
| 5 | BRR-layer | 51.38 | 71.45 | 72.01 | 75.73 | 63.74 | 80.65 | 83.29 | 83.99 |
| 5 | BRR-matrix | 51.50 | 72.35 | 73.16 | 76.22 | 63.98 | 80.86 | 83.55 | 84.31 |
| 10 | Channel Merging | 53.65 | | | | 64.41 | | | |
| 10 | FlexMerge | 59.54 | 72.11 | 69.23 | 76.04 | 69.88 | 81.34 | 81.62 | 83.60 |
| 10 | Shared | 57.40 | 73.79 | 73.07 | 77.81 | 70.12 | 82.03 | 83.85 | 85.12 |
| 10 | BRR-layer | 61.10 | 77.53 | 76.31 | 80.40 | 74.07 | 84.77 | 85.84 | 86.70 |
| 10 | BRR-matrix | 61.87 | 78.38 | 77.58 | 80.83 | 74.54 | 84.96 | 86.13 | 86.84 |
| 20 | Channel Merging | 55.29 | | | | 65.67 | | | |
| 20 | FlexMerge | 69.82 | 76.51 | 72.00 | 79.18 | 79.08 | 83.99 | 82.45 | 85.64 |
| 20 | Shared | 67.84 | 78.02 | 74.59 | 80.67 | 79.36 | 85.36 | 85.10 | 87.03 |
| 20 | BRR-layer | 72.57 | 81.22 | 78.03 | 82.62 | 83.20 | 87.00 | 86.61 | 88.02 |
| 20 | BRR-matrix | 74.66 | 81.99 | 78.99 | 83.10 | 83.68 | 87.18 | 86.77 | 88.15 |

Channel Merging uses its own TA-style rule and is listed in the TA columns. Zero-shot: 42.05 (B/32), 48.11 (L/14);
individual experts: 85.68 (B/32), 89.79 (L/14).

## 6. Outputs

```
outputs/
  banks/<arm>__<op>.pt          merged task vectors: {parameter key: [K tensors]} (deleted after --mode all)
  val/<arm>__<op>/<task>.json   {"scores": {"<alpha>": {"n": images, "accuracy": fraction}}, ...} on <= 1000 validation images
  selected/<arm>__<op>.json     {"alpha": selected, "val": mean validation accuracy, "trials": [...], "at_grid_edge": bool}
  test/<arm>__<op>/<task>.json  same format, test split, at alpha = 1 and at the selected alpha
  stats/<arm>__cm.json          Channel Merging only: stored bytes and index size
  logs/                         scripts/reproduce.sh logs
```

Storage: `scripts/summarize.py` reports the merged weights in backbone copies (K for shared grouping and BRR, 9.95 for
FlexMerge at K=10 on ViT-B/32). It also reports the routing index, one byte per task for every distinct grouping.

## License

Code: MIT (see `LICENSE`). Datasets keep their original licenses (`datasets/DATASETS.md`). The expert checkpoints are
released for research use.
