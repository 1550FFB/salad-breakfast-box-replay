# Breakfast-box numerical replay

Companion to the manuscript by Wenbo Zhan and Haitao Meng, *From Composition Scores to System Alarms Under Synthetic Capture Shifts in Logical Anomaly Detection*.

This package reproduces the breakfast-box comparison in main-text Table 3 and the alarm counts in Table S6 of Online Resource 1. The calculation starts from archived composition, appearance and regional scores for 62 clean validation normals and 275 test specimens. The inputs contain numerical arrays, dataset sample identifiers and paired resampling indices. RGB images, masks and model weights are absent.

## Run the replay

With Python 3.10 and NumPy 1.26.4:

```sh
python -m pip install -r requirements.txt
python -I -B calculate.py --inputs inputs --out results_replay
```

Choose a fresh output directory on subsequent runs. The calculator verifies the input SHA-256 hashes in `inputs/INPUTS.json`.

| Output | Contents |
| --- | --- |
| `retention.csv` | Table 3 values, including paired intervals for composition gain, fused gain and their ratio |
| `alarm_counts.csv` | Alarm counts under each pure condition using each system's own clean-validation maximum |
| `paired.csv` | Composition and fusion comparisons for the clean and half-mixed evaluations |
| `branches.csv`, `draw_auroc.csv` | Per-condition ranking and individual allocation results |
| `calibration_checks.csv` | Replay agreement with archived calibration |

For 15% and 20% edge-replicated shrinkage, the mean half-mixed logical AUROC increases by 24.00233 pp in composition and 0.31296 pp after fusion. The fused change has a paired image interval of [0.00128, 0.64877] pp. Under each pure shrinkage condition, both systems flag 102 of 102 normal specimens and 83 of 83 logical anomalies. The intervals describe test-image resampling with fixed model weights and clean calibration.

## Data provenance

The numerical inputs were computed for this study from the breakfast-box category of [MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad). The package preserves the original sample identifiers and order for replay. The upstream dataset is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The derived numerical inputs in this repository are provided under the same license for noncommercial research. The replay covers this category and comparison from frozen numerical inputs.

Dataset citation: Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger, and Carsten Steger. *Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization*. IJCV, 2022. [DOI](https://doi.org/10.1007/s11263-022-01578-9).
