# Why Does Dynamic Tanh Struggle to Replace Batch Normalization in ResNets?

This repository trains ResNet-20 with BN, GroupNorm, LayerNorm, DyT or Derf at every normalization site, with the DyT variants and interventions studied in the report, and produces the tables and figures from the saved runs. It accompanies our CMP784 (Deep Learning) final report.

## Files

| File | Purpose |
|---|---|
| `models.py` | ResNet-20/32/56 and the normalization layers: BN, GN, LN, DyT, Derf, and the DyT variants (per-channel alpha, shift, batch or group centering), plus scaled weight standardization |
| `data.py` | CIFAR-10, CIFAR-100 and Tiny-ImageNet loaders and the class-balanced validation split |
| `naming.py` | Variant options and the run-directory naming rule shared by `train.py` and `run_matrix.py` |
| `train.py` | Trains one run and writes its logs; resumes from its checkpoint after an interruption |
| `run_matrix.py` | Runs a grid of datasets, norms and seeds, in parallel, with retry and stall detection; finished runs are skipped |
| `aggregate.py` | Quick summary of best and last accuracy over seeds (used during the project) |
| `analysis/classify_runs.py` | Assigns every run one status (stable / partial / collapsed / no learning) and writes `runs_classified.csv`, `summary.csv` and `summary.md` |
| `analysis/make_tables.py` | Builds the LaTeX tables from `runs_classified.csv` |
| `analysis/signal_prop.py` | Signal-propagation analysis: input scale per site at initialization (Figure 1) and collapse dynamics during training (Figure 2) |
| `colab.ipynb` | Colab notebook with the commands of all CIFAR experiments, in the order the experiments were run |
| `experiments.md` | Command and tag for every table of the report |
| `results/` | `runs_classified.csv` (one row per run, 240 runs) and `summary.csv` (per-setting summary) |

## Requirements

- Python 3.10 and the packages in `requirements.txt` (PyTorch 2.6 with CUDA was used).
- A CUDA GPU. Training code uses the GPU directly and does not run on the CPU. The analysis scripts in `analysis/` run on the CPU.
- Run time on one Colab T4 GPU with two runs in parallel: about 13 s per epoch for BN and 19 s per epoch for DyT on CIFAR, that is, about 20 to 35 minutes for a 100-epoch run. The Tiny-ImageNet runs were made on a local GPU, so their run time is not given here.

## Folder layout

By default all scripts use the folder that contains `code/` as the project folder:

```
<project dir>/
  code/      this folder
  data/      datasets (created on first use)
  runs/      one subfolder per run (created by train.py)
  figures/   figures (created by signal_prop.py)
```

## Data

CIFAR-10 and CIFAR-100 are downloaded by torchvision into `<project dir>/data` on first use. Tiny-ImageNet is downloaded from the original Stanford CS231n address and converted by `data.py` on first use. Download Tiny-ImageNet once with a single run before starting parallel runs, so that two processes do not extract it at the same time.

## Quick start

```
pip install -r requirements.txt
python train.py --norm bn --epochs 1 --subset 1000 --tag smoke      # smoke test
python train.py --dataset cifar100 --norm dyt --seed 0 --epochs 100 --tag e100v2
```

Always pass `--epochs 100` to reproduce the report; the default of `train.py` is 60 epochs. The run-directory name contains the dataset, norm, depth, seed, structural options and the tag, but not the learning rate, the number of epochs or the alpha settings. A run whose directory already contains `final.json` is skipped, so use a different `--tag` for every new setting (the report uses the tags listed in `experiments.md`).

## Training recipe

SGD with Nesterov momentum 0.9, batch size 128, learning rate 0.1 (or `--lr`), one epoch of linear warm-up, cosine decay, mixed precision (`--no_amp` for fp32). Weight decay 5e-4 is applied only to parameters with more than one dimension; alpha, gamma, beta, shifts, biases and ReZero scales are excluded. DyT and Derf use a scalar alpha initialized to 0.5 unless `--alpha0` or `--alpha_per_channel` is given.

A run is stopped as collapsed when, from epoch 5 on, its training accuracy stays at or below 1.5 times chance for three consecutive epochs (`--collapse_patience`), or when the loss diverges.

## Outputs of a run

| File | Content |
|---|---|
| `config.json` | All arguments |
| `metrics.csv` | Per epoch: train and test loss and accuracy, validation metrics if `--val_size` is set, learning rate, gradient norm (before clipping) and the fraction of clipped steps |
| `diag.csv` | Per epoch and normalization site, on a fixed batch: input mean, per-channel input standard deviation, alpha, saturation rate |
| `wnorm.csv` | Per epoch: norm of the stem convolution weight, mean and maximum convolution weight norm (with the name of the largest), classifier weight norm |
| `final.json` | Best and last test accuracy, collapse epoch, and validation-based selection if used |
| `log.txt` | Console output of the run (written by `run_matrix.py`) |
| `ckpt.pt` | Checkpoint for resuming; deleted when the run finishes |
| `model_final.pt` | Final weights (not included in the submission) |

## Reproducing the report

1. Run the experiments with the commands in `experiments.md`, or with the notebook (see below).
2. Classify the runs. Give the run directories in priority order; if a run name occurs in several directories, the last one wins. The output goes to `results/` by default.
   ```
   python analysis/classify_runs.py --roots <project dir>/runs
   ```
3. Build the tables. By default this reads `results/runs_classified.csv` and writes `results/tex/`.
   ```
   python analysis/make_tables.py
   ```
   The report uses compact versions of these tables: T1 is Table 1; T3 and T4 are Table 2; T5 is Table 3; T6 is Table 4 (its pc and pc + gctr rows come from T5 and T9); T9 is Table 5. T2 (FP32) and T8 (validation check) are reported in the text, and T7 (Tiny-ImageNet) is part of Table 5 and the text.
4. Build the figures. Figures are written to `<project dir>/figures`.
   ```
   python analysis/signal_prop.py --part init --download    # Figure 1: needs only CIFAR-100
   python analysis/signal_prop.py --part train              # Figure 2: needs the runs
   ```
   `--download` fetches CIFAR-100 if it is missing; without it and without the data, Figure 1 is computed on random normal inputs and a warning is printed. Figure 2 reads `diag.csv` of the selected runs from `<project dir>/runs`; change `RUNS` at the top of `signal_prop.py` if the runs are elsewhere. With the default `--part all`, Figure 2 is skipped with a message when the runs are missing.

`results/runs_classified.csv` contains the classified results of all 240 runs used in the report, so step 3 and Figure 1 can be checked without retraining.

## Using the Colab notebook

The notebook expects this folder layout on Google Drive:

```
MyDrive/DL_Project/
  code/      the contents of this folder
  data/      dataset cache (filled by the "Data cache" cell)
  runs/      run outputs
```

Open `code/colab.ipynb` in Colab with a GPU runtime and run the "Setup" and "Data cache" cells first. To use another Drive folder, change `PROJ` in the Setup cell and the paths in the run cells. Some cells write logs to `DL_Project/logs_h45/`. Most cells fix `--epochs 100` in the command itself, so changing `EPOCHS` in the Setup cell affects only the cells that use it.
