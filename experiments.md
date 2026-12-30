# Experiments

Every result in the report comes from `run_matrix.py`. Below, `$C` is the shared part of the command:

```
C="--epochs 100 --seeds 0 1 2 --parallel 2 --data_root <data dir> --out_dir <runs dir>"
```

The learning rate is 0.1 unless `--lr` is given. Runs at learning rate 0.05 use a tag that starts with `e100v2_lr005`. The tag is part of the run-directory name (see `naming.py`), so a new tag never overwrites an existing run. Finished runs are skipped, so any command can be re-run after an interruption.

All CIFAR runs were made on Colab T4 GPUs with `colab.ipynb`. The Tiny-ImageNet and FP32 runs were made on a local GPU with the same commands.

## Table 1: normalization layers (H3)

| Setting | Command |
|---|---|
| LR 0.1 | `python run_matrix.py $C --datasets cifar10 cifar100 --norms bn gn ln dyt derf --tag e100v2` |
| LR 0.05 | `python run_matrix.py $C --datasets cifar10 cifar100 --norms bn gn ln dyt derf --lr 0.05 --tag e100v2_lr005` |
| LR 0.02 (text) | `python run_matrix.py $C --datasets cifar10 --norms dyt --lr 0.02 --tag e100v2_lr002` (CIFAR-100: `--seeds 0`) |
| FP32 control (text) | add `--no_amp` and use tag `e100v2_fp32` (LR 0.1: DyT, CIFAR-10 and CIFAR-100) or `e100v2_lr005_fp32` (LR 0.05: DyT on CIFAR-100, Derf on both) |

## Table 2: frequency (H1) and residual structure (H2)

H1 settings were run at both learning rates on both datasets; H2 settings only where Table 2 shows a value. The tag matches the learning rate (`e100v2` or `e100v2_lr005`).

| Setting | Extra arguments |
|---|---|
| n1 only | `--norms dyt --layout n1_only` |
| n2 only | `--norms dyt --layout n2_only` |
| BN half | `--norms dyt --bn_frac 0.5` |
| plain | `--norms bn dyt --arch plain` (DyT plain: `--seeds 0`) |
| ReZero | `--norms bn dyt --res_scale rezero` |

## Table 3: initial scale (H4), per-channel scale and shift (H5)

CIFAR-100 screening used `--seeds 0`; settings that looked promising were repeated with seeds 1 and 2 and on CIFAR-10. The full tag is the base tag followed by the suffix: `e100v2<suffix>` at LR 0.1 and `e100v2_lr005<suffix>` at LR 0.05 (for example `e100v2_a10` and `e100v2_lr005_a10`).

| Setting | Extra arguments | Tag suffix |
|---|---|---|
| alpha0 = 0.1 / 0.25 / 1.0 / 2.0 | `--norms dyt --alpha0 <value>` | `_a01`, `_a025`, `_a10`, `_a20` |
| per-channel alpha | `--norms dyt --alpha_per_channel` | `_pc` |
| shift | `--norms dyt --shift` | `_sh` |
| pc + shift | `--norms dyt --alpha_per_channel --shift` | `_pcsh` |
| pc + alpha0 = 1.0 | `--norms dyt --alpha_per_channel --alpha0 1.0` | `_pca10` |

Example: `python run_matrix.py $C --datasets cifar100 --norms dyt --alpha_per_channel --tag e100v2_pc`.
The check of alpha0 = 0.25 with a longer collapse patience used `--seeds 0 --alpha0 0.25 --lr 0.05 --collapse_patience 20 --tag e100v2_lr005_a025_p20`.

## Table 4: cause of the collapse (H6)

All rows: `python run_matrix.py $C --datasets cifar100 --norms dyt <extra> --tag <tag>` at LR 0.1.

| Row | Extra arguments | Tag |
|---|---|---|
| BN / identity stem (H6a) | `--stem_norm bn` / `--stem_norm identity` | `e100v2` |
| Batch-mean centering (H6b) | `--dyt_center` | `e100v2_ctr` |
| Stem weight cap (H6c) | `--conv1_maxnorm 8` | `e100v2_c1max8` |
| Scaled weight standardization (H6d) | `--ws` | `e100v2_ws` |
| Centering + stem cap | `--dyt_center --conv1_maxnorm 8` | `e100v2_ctr_c1max8` |
| Gradient clipping 1.0 / 5.0 | `--grad_clip 1.0` / `--grad_clip 5.0` | `e100v2_gclip` / `e100v2_gclip5` |
| pc + group centering | `--alpha_per_channel --dyt_center --dyt_center_mode group` | `e100v2_pc_gctr` |
| pc + centering | `--alpha_per_channel --dyt_center` | `e100v2_pc_ctr` |

Per-epoch weight norms are written by every run (`wnorm.csv`). The two runs discussed in the text used `--seeds 0` with tags `e100v2_wn` (LR 0.1) and `e100v2_lr005_wn` (LR 0.05).

## Table 5: generalization

| Setting | Command |
|---|---|
| CIFAR-10 pc + centering | `python run_matrix.py $C --datasets cifar10 --norms dyt --alpha_per_channel --dyt_center --tag e100v2_pc_ctr` |
| Tiny-ImageNet BN, GN | `python run_matrix.py $C --datasets tinyimagenet --norms bn gn --tag e100v2` |
| Tiny-ImageNet DyT, DyT alpha0 = 1.0 | `... --datasets tinyimagenet --norms dyt --lr 0.05 --tag e100v2_lr005` and `... --alpha0 1.0 --lr 0.05 --tag e100v2_lr005_a10` |
| Tiny-ImageNet pc, pc + centering | `... --datasets tinyimagenet --norms dyt --alpha_per_channel --tag e100v2_pc` and `... --alpha_per_channel --dyt_center --tag e100v2_pc_ctr` |

Tiny-ImageNet uses a stride-2 stem automatically (`data.py`).

## Protocol check (Section 3.3)

```
python run_matrix.py $C --datasets cifar100 --norms bn --val_size 5000 --tag e100v2_val
python run_matrix.py $C --datasets cifar100 --norms dyt --alpha_per_channel --val_size 5000 --tag e100v2_val_pc
```

## Runs not in the tables

Some runs were made as additional checks and are excluded from the tables: `e200v2` (200 epochs, BN and DyT on CIFAR-10), the runs with tag suffix `_p20` (longer collapse patience), and the single runs `_wn` and `_lr002`. Only the last two are mentioned in the report text.
