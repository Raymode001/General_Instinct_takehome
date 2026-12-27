# Final test

Commit `d229f46923835a22fe3aae9bf3c9e14539f62161`, unlocked 2026-12-27 17:30:34 -0500. 1300 runs: 100 starts x (4 policies x 3 training seeds + the scripted expert).
Each cell: seed 1 / 2 / 3, then average ± standard deviation over the seeds. Errors, forces, times and swing are medians.

| | BC checkpoint | BC all data | BC successes | IQL | Scripted expert |
|---|---|---|---|---|---|
| **placed** (%) | 0 / 3 / 9 → 4.00 ± 4.58 | 17 / 4 / 22 → 14.33 ± 9.29 | 33 / 46 / 11 → 30.00 ± 17.69 | 31 / 24 / 14 → 23.00 ± 8.54 | 100 |
| clean placed (%) | 0 / 3 / 9 → 4.00 ± 4.58 | 17 / 4 / 22 → 14.33 ± 9.29 | 33 / 46 / 11 → 30.00 ± 17.69 | 31 / 24 / 14 → 23.00 ± 8.54 | 100 |
| attached (%) | 66 / 31 / 81 → 59.33 ± 25.66 | 94 / 74 / 82 → 83.33 ± 10.07 | 78 / 92 / 87 → 85.67 ± 7.09 | 86 / 72 / 85 → 81.00 ± 7.81 | 100 |
| reached the wall (%) | 61 / 26 / 62 → 49.67 ± 20.50 | 93 / 70 / 58 → 73.67 ± 17.79 | 76 / 82 / 66 → 74.67 ± 8.08 | 86 / 55 / 60 → 67.00 ± 16.64 | 100 |
| position error, placed (mm) | - / 7.53 / 6.29 → 6.91 ± 0.87 | 7.10 / 8.62 / 5.28 → 7.00 ± 1.67 | 5.74 / 3.72 / 7.02 → 5.49 ± 1.66 | 5.56 / 3.43 / 4.94 → 4.64 ± 1.10 | 0.04 |
| angle error, placed (deg) | - / 0.26 / 0.56 → 0.41 ± 0.21 | 0.25 / 0.27 / 0.19 → 0.24 ± 0.04 | 0.16 / 0.32 / 0.35 → 0.28 ± 0.10 | 0.41 / 0.25 / 0.34 → 0.33 ± 0.08 | 0.00 |
| above 20 N or forbidden collision (%) | 13 / 18 / 20 → 17.00 ± 3.61 | 17 / 13 / 3 → 11.00 ± 7.21 | 11 / 10 / 9 → 10.00 ± 1.00 | 14 / 9 / 13 → 12.00 ± 2.65 | 0 |
| - above 20 N at the wall (%) | 0 / 18 / 18 → 12.00 ± 10.39 | 15 / 10 / 3 → 9.33 ± 6.03 | 8 / 10 / 4 → 7.33 ± 3.06 | 13 / 8 / 11 → 10.67 ± 2.52 | 0 |
| - arm or tool hit rack, wall, floor or itself (%) | 0 / 0 / 0 → 0.00 ± 0.00 | 0 / 0 / 0 → 0.00 ± 0.00 | 0 / 0 / 0 → 0.00 ± 0.00 | 0 / 0 / 0 → 0.00 ± 0.00 | 0 |
| - panel touched the rack again after lifting (%) | 0 / 0 / 4 → 1.33 ± 2.31 | 0 / 0 / 0 → 0.00 ± 0.00 | 0 / 0 / 0 → 0.00 ± 0.00 | 0 / 0 / 1 → 0.33 ± 0.58 | 0 |
| - panel touched the wall outside the target zone (%) | 13 / 0 / 0 → 4.33 ± 7.51 | 3 / 3 / 0 → 2.00 ± 1.73 | 3 / 0 / 5 → 2.67 ± 2.52 | 3 / 2 / 1 → 2.00 ± 1.00 | 0 |
| highest wall force, runs reaching the wall (N) | 14.31 / 20.23 / 17.09 → 17.21 ± 2.96 | 15.12 / 16.89 / 13.29 → 15.10 ± 1.80 | 14.30 / 13.99 / 14.23 → 14.17 ± 0.16 | 11.62 / 11.36 / 14.31 → 12.43 ± 1.63 | 4.71 |
| time, placed runs (s) | - / 21.30 / 19.80 → 20.55 ± 1.06 | 21.70 / 20.85 / 24.60 → 22.38 ± 1.97 | 19.40 / 22.80 / 22.60 → 21.60 ± 1.91 | 21.30 / 24.10 / 21.60 → 22.33 ± 1.54 | 16.30 |
| time, all runs (s) | 17.50 / 30 / 19.55 → 22.35 ± 6.70 | 20.45 / 20.50 / 30 → 23.65 ± 5.50 | 20.20 / 22.20 / 27.20 → 23.20 ± 3.61 | 25 / 26.55 / 27.55 → 26.37 ± 1.28 | 16.30 |
| movement swing (mm) | 12.69 / 12.47 / 13.38 → 12.84 ± 0.48 | 13.65 / 14.75 / 13.59 → 14.00 ± 0.66 | 14.13 / 13.67 / 12.83 → 13.54 ± 0.66 | 14.51 / 15.01 / 14.19 → 14.57 ± 0.41 | 2.11 |

## Failures by cause (runs of 100)

| | BC checkpoint | BC all data | BC successes | IQL | Scripted expert |
|---|---|---|---|---|---|
| weld broke at the wall | 61 / 4 / 35 → 33.3 | 60 / 53 / 24 → 45.7 | 35 / 23 / 41 → 33.0 | 17 / 15 / 28 → 20.0 | 0 |
| time ran out: never attached | 34 / 69 / 19 → 40.7 | 6 / 26 / 18 → 16.7 | 22 / 8 / 13 → 14.3 | 14 / 28 / 15 → 19.0 | 0 |
| pressed the wall above 20 N | 0 / 18 / 18 → 12.0 | 15 / 10 / 3 → 9.3 | 8 / 10 / 4 → 7.3 | 13 / 8 / 11 → 10.7 | 0 |
| time ran out: never reached the wall | 0 / 0 / 2 → 0.7 | 1 / 0 / 23 → 8.0 | 2 / 2 / 20 → 8.0 | 0 / 7 / 25 → 10.7 | 0 |
| time ran out: touched the wall, never flush for 0.3 s | 0 / 1 / 0 → 0.3 | 1 / 3 / 9 → 4.3 | 0 / 3 / 9 → 4.0 | 25 / 8 / 7 → 13.3 | 0 |
| weld broke at the rack | 5 / 3 / 12 → 6.7 | 0 / 4 / 1 → 1.7 | 0 / 8 / 1 → 3.0 | 0 / 10 / 0 → 3.3 | 0 |
| time ran out: attached, never lifted | 0 / 2 / 5 → 2.3 | 0 / 0 / 0 → 0.0 | 0 / 0 / 0 → 0.0 | 0 / 0 / 0 → 0.0 | 0 |
| time ran out after release | 0 / 0 / 0 → 0.0 | 0 / 0 / 0 → 0.0 | 0 / 0 / 1 → 0.3 | 0 / 0 / 0 → 0.0 | 0 |

## 95 % intervals, placed

| | average | 95 % interval |
|---|---|---|
| BC checkpoint | 4.0 | 0.0 to 15.4 |
| BC all data | 14.3 | 0.0 to 36.5 |
| BC successes | 30.0 | 0.0 to 73.9 |
| IQL | 23.0 | 2.5 to 43.5 |
| Scripted expert (starts only) | 100 | 96.4 to 100.0 |

| Difference in points | average | 95 % interval | each seed | can the data tell them apart? |
|---|---|---|---|---|
| IQL minus BC checkpoint | +19.0 | -12.2 to +50.2 | +31 / +21 / +5 | **no** |
| IQL minus BC all data | +8.7 | -27.8 to +45.1 | +14 / +20 / -8 | **no** |
| IQL minus BC successes | -7.0 | -39.9 to +25.9 | -2 / -22 / +3 | **no** |
