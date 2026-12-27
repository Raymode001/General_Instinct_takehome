# Status (2026-12-27)

| Stage | State | Result |
|---|---|---|
| 1. Simulator | Done, approved | Four tests pass, scripted placement 20 of 20 random starts |
| 2. Task and reward | Done, approved | Script places 100 of 100 |
| 3. Scripted expert | Done | `TaskScript`, same 100 of 100 |
| 4. Synthetic human recordings | Done, approved | 78 of 100 replays place the panel; 43 of 50 on new recordings |
| 5. Behavioural cloning | Done, below target | Final policy places 10 of 100 validation starts (its three training seeds: 0, 4, 10) and reaches the wall in 59; target was 80 reaching the wall |
| 6. Data for offline RL | Done, locked | 1,828 runs, 359,002 steps: 1,148 placed, 349 touched the wall but not placed, 331 failed earlier |
| 7. Offline RL | Not started | |
| 8. Final test | Not started | 100 reserved starts, never used so far |

**Final BC policy:** `policies/bc_final.pt`. One action per step, does not see its previous action.

**Main problem now:** contact with the wall. The panel arrives a little tilted or off to the side and the weld breaks by torque.

**For comparisons:** always all three seeds of that version (`policies/bc2/corrections_a1_noprev_s0` to `s2`), not only the best one.

**Known, not fixed:** while carrying, the BC policy's speed swings about once a second. The training data does not do this.

**Dataset for stage 7:** `data/offline`, load with `drywall_sim.offline_data.load_offline("train")`. It is locked by checksum: do not change it.

Copies of one recording share its seed: the dataset's `train` / `check` split respects that. The 12 stopping recordings are in `policies/bc/split.json`.

Reasons and limits: [DECISIONS.md](DECISIONS.md). How to run: [README.md](README.md).
