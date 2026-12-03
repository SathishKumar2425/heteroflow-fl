# HeteroFlow-FL (reference implementation)

Cross-silo non-IID partition construction and evaluation for federated intrusion detection on
Edge-IIoTset, following the paper "HeteroFlow-FL: Cross-Silo Non-IID Partitioning for Reproducible
Federated Intrusion Detection". Pure NumPy/pandas/scikit-learn (no GPU, no PyTorch).

## What is implemented

| Paper element | Code |
|---|---|
| Uniform 120k sample, rare-class removal, strict timestamp parsing (no synthetic times), service inference, 39-style numeric features | `heteroflow/data.py` |
| Device-exclusive joint silo optimizer (LPT init, seeded device moves/swaps, objective Eq. 2, size gates) | `heteroflow/partition.py` |
| IID / label-Dirichlet / service / temporal / device-only baselines (equal-size Dirichlet allocator) | `heteroflow/partition.py` |
| JSD heterogeneity (Eq. 1, base 2) with CIs across seeds | `partition.py`, `pipeline.py` |
| Closed-set split (chronological 70/15/15 per silo-class) and strict-future split (per-silo time, global cuts) | `partition.py` |
| MLP (96 ReLU), class-weighted CE, FedAvg, FedProx (mu=0.01), centralized, local-only, majority | `model.py`, `fed.py` |
| Macro-F1, balanced acc., accuracy, OvR macro-AUROC, worst-silo F1, 95% CI (Eq. 4), paired t / Wilcoxon | `metrics.py` |
| Max-softmax open-set (1 - MSP) known-class F1 / unknown AUROC | `pipeline.py` |
| Nine claim gates, row manifest, metadata and hashes | `pipeline.py` |

![Macro-F1 by scenario](results/macro_f1.svg)

## Reproduce

```bash
pip install -r requirements.txt
python scripts/download_data.py          # fetches ML-EdgeIIoT-dataset.csv (82 MB) into data/
python run_experiment.py                 # 5 seeds, 30 rounds; ~6 min on 1 CPU core
python -m pytest -q tests
```
Outputs in `results/`: `results.json` (everything, per-seed raw metrics), `RESULTS.md` (tables),
`macro_f1.svg`, `manifest_seed42.csv.gz` (row-level silo assignments and splits; written by the run, not committed to the repo), `seed_*.json`
(per-seed cache; delete to recompute; the run resumes from it). Flags: `--csv`, `--rounds`,
`--sample-size`, `--opt-steps`, `--seeds`.

## Results of the committed run vs the paper

Real run: 5 seeds (42, 52, 62, 72, 82), 30 rounds, 107,991 analysed flows. Mean macro-F1 with
95% CI half-width (Eq. 4). Full tables in `results/RESULTS.md`, raw per-seed values in `results/results.json`.

| Model | This run | Paper |
|---|---|---|
| Centralized | 0.486 +/- 0.007 | 0.609 |
| Local-only | 0.551 +/- 0.013 | 0.574 |
| IID-FedAvg | 0.467 +/- 0.005 | 0.499 |
| Service-FedAvg | 0.459 +/- 0.013 | 0.481 |
| Temporal-FedAvg | 0.455 +/- 0.015 | 0.472 |
| Joint-FedProx | 0.415 +/- 0.032 | 0.428 |
| Joint-FedAvg | 0.414 +/- 0.032 | 0.422 |
| Device-FedAvg | 0.370 +/- 0.002 | 0.422 |
| Label-FedAvg | 0.370 +/- 0.019 | 0.286 |
| Majority | 0.023 | 0.073 |

Other numbers: joint JSD class 0.332, service 0.373, time 0.104 (paper 0.498 / 0.699 / 0.187);
worst-silo macro-F1 Joint-FedAvg 0.245 (paper 0.036); IID minus Joint FedAvg 0.053, paired t p=0.044,
Wilcoxon p=0.0625 (paper 0.077); FedProx minus FedAvg +0.0012, p=0.45; strict-future unknown AUROC
0.691 (95% CI 0.623-0.760; paper 0.924), known-class macro-F1 0.280 (paper 0.199). All nine gates pass.

**Reproduced:** IID > Joint ordering, a small non-significant FedProx gain, a large accuracy vs
macro-F1 gap. **Not reproduced:** Joint is clearly better than Device-only here (paper: equal);
Label-only is not the worst scenario; Local-only beats Centralized; absolute JSD, worst-silo F1 and
open-set AUROC differ. These differences come from the dataset file and the choices listed below,
and nothing was tuned to match the paper.

## Important deviations from the paper (read before comparing numbers)

1. **Dataset file.** The paper used the Kaggle `DNN-EdgeIIoT-dataset.csv` (2,219,201 rows). Kaggle
   needs credentials, so this project downloads the public `ML-EdgeIIoT-dataset.csv` (157,800 rows,
   same Edge-IIoTset flows/columns, 15 classes) from a Hugging Face mirror. The 120,000-row uniform
   sample therefore covers 76% of the file instead of 5.4%. To use the DNN file: `--csv path`.
2. **Timestamps.** In this CSV `frame.time` only holds ` YYYY HH:MM:SS.fffffffff` (the month/day was
   lost to a comma split), so the authentic temporal signal is time of day. Rows that do not parse
   (all DDoS_UDP and MITM, 12,009 sampled rows) are excluded, as in the paper for DDoS-UDP.
   "Strict future" is thus "later time of day", a weaker notion than calendar time.
3. **Devices.** The file has only 3-4 private hosts, too few for four device-exclusive silos, so a
   device group is the source host (`ip.src_host`, 13,504 groups).
4. **Classes/features.** 13 classes and 32 numeric features survive (paper: 12 and 39). Port columns are treated as
   service metadata and excluded from features.
5. **Unspecified in the paper, our choices:** 30 federated rounds, Adam local optimizer (lr 1e-3,
   state reset per round), Dirichlet alpha 0.5 for service/temporal skew, 5 time bins, 20,000
   optimizer proposals, scaled features clipped at +-10 SD, validation-macro-F1 checkpoint selection,
   a new joint partition per seed (the paper reports one fixed partition).
6. Test sets differ across partition scenarios because the closed-set split is per silo-class.
   Centralized and local-only are trained on the joint partition's split.

See `results/RESULTS.md` for the numbers produced by the committed run.

## Data

The dataset is not included. `scripts/download_data.py` downloads it from a Hugging Face mirror.
Edge-IIoTset is by Ferrag et al. (CC BY 4.0, IEEE DataPort DOI 10.21227/mbc1-1h68); cite the original authors if you use it.
