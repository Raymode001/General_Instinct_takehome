# Status (2026-12-27)

| Stage | State | Result |
|---|---|---|
| 1. Simulator | Done, approved | Four tests pass, scripted placement 20 of 20 random starts |
| 2. Task and reward | Done, approved | Script places 100 of 100 |
| 3. Scripted expert | Done | `TaskScript`, same 100 of 100 |
| 4. Synthetic human recordings | Done, approved | 78 of 100 replays place the panel; 43 of 50 on new recordings |
| 5. Behavioural cloning | Done, below target | Final policy places 10 of 100 validation starts (its three training seeds: 0, 4, 10) and reaches the wall in 59; target was 80 reaching the wall |
| 6. Data for offline RL | Not started | |
| 7. Offline RL | Not started | |
| 8. Final test | Not started | 100 reserved starts, never used so far |

**Final BC policy:** `policies/bc_final.pt`. One action per step, does not see its previous action.

**Main problem now:** contact with the wall. The panel arrives a little tilted or off to the side and the weld breaks by torque.

**Data available for stage 6** (all with rewards for every step)

| Folder | Runs | Of which failed |
|---|---|---|
| `data/replays` (four methods, same 100 recordings; plus high-error runs, report only) | 400 | 240 |
| `data/more` | 333 | 69 |
| `data/corrections`, `data/corrections_failed` (disturbed copies) | 264 + 14 | 14 |

Copies of one recording share its seed: always split by seed. The 12 stopping recordings are in `policies/bc/split.json`.

Reasons and limits: [DECISIONS.md](DECISIONS.md). How to run: [README.md](README.md).
