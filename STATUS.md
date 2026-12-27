# Status (2026-12-27)

| Stage | State | Result |
|---|---|---|
| 1. Simulator | Done, approved | Four tests pass, scripted placement 20 of 20 random starts |
| 2. Task and reward | Done, approved | Script places 100 of 100 |
| 3. Scripted expert | Done | `TaskScript`, same 100 of 100 |
| 4. Synthetic human recordings | Done, approved | 78 of 100 replays place the panel; 43 of 50 on new recordings |
| 5. Behavioural cloning | Done, below target | Final policy places 10 of 100 validation starts (its three training seeds: 0, 4, 10) and reaches the wall in 59; target was 80 reaching the wall |
| 6. Data for offline RL | Done, locked | 1,828 runs, 359,002 steps: 1,148 placed, 349 touched the wall but not placed, 331 failed earlier |
| 7. Offline RL (IQL) | Done | Placed per 100 new validation starts, average of three training seeds: BC unchanged 6, BC continued on all data 16, BC continued on successes 26, IQL 27. IQL does not beat BC on successes |
| 8. Final test | Done, run once | Placed per 100 final starts, average of three training seeds: BC checkpoint 4, BC all data 14, BC successes 30, IQL 23; scripted expert 100. The intervals are wide: IQL cannot be told apart from any of the other three |

**Final test:** `outputs/final/report.md` and `results.png`. The policies must not be changed or chosen again using these numbers.

**BC policy of stage 5:** `policies/bc_final.pt`. One action per step, does not see its previous action.

**Main problem now:** contact with the wall. The panel arrives a little tilted or off to the side and the weld breaks by torque.

**For comparisons:** always all three seeds of every policy, not only the best one.

**Known, not fixed:** while carrying, the BC policy's speed swings about once a second. The training data does not do this.

**Stage 7 policies:** frozen in `policies/stage7` (four policies, three seeds each, checksums in `LOCK.json`). Full table: `outputs/iql/report.md`. IQL tried four settings, each continued BC one.

**Dataset for stage 7:** `data/offline`, load with `drywall_sim.offline_data.load_offline("train")`. It is locked by checksum: do not change it.

Copies of one recording share its seed: the dataset's `train` / `check` split respects that. The 12 stopping recordings are in `policies/bc/split.json`.

Reasons and limits: [DECISIONS.md](DECISIONS.md). How to run: [README.md](README.md).
