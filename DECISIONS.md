# Stage 1 decisions

Each entry: what was decided, and why. "User" marks decisions made or approved by the project owner.

| # | Decision | Reason |
|---|---|---|
| 1 | (User) Single Franka Panda, no hand; a flat suction-style tool on the wrist | The PDF allows a single arm. The Panda's fingers cannot grip the face of a 0.6 m panel. |
| 2 | (User) Panel 0.6 x 0.4 x 0.01 m, 1 kg, mass configurable | Inside the PDF's 1-3 kg range. Real drywall this size is about 1.5-1.9 kg, so mass must be easy to change. |
| 3 | (User) "No collision" in test 3: robot and tool never touch rack or wall. Panel may touch the rack only until lift-off, and the wall only in the final approach, within 20 mm / 5 deg of the target and below 20 N | The panel starts on the rack and ends flush on the wall, so "no contact at all" is impossible. The PDF asks for controlled contact. |
| 4 | (User) Start randomization: +/-5 cm sideways, 8-15 deg lean, +/-10 deg turn, with the rack turning with the panel | A leaning panel must sit on its bottom edge and flat against the rack, or it slides or falls. |
| 5 | (User) Reach is checked at the extremes of the start range before anything else is built; if it fails, propose a new layout and stop | A bad layout would invalidate all later work. |
| 6 | (User) Final approach is slow and aims for under 10 N wall force. 20 N is the failure limit. If the weld breaks on contact, fix the approach, never the weld limit | Raising the limit would hide a bad approach. |
| 7 | (User) Fixture may switch on only if the panel is within 20 mm / 5 deg AND touching the wall AND no part of its back face is more than 3 mm from the wall | Stops the fixture from "catching" a panel in mid-air. |
| 8 | (User) The commanded tool pose may lead the actual tool pose only by a configurable cap | When the tool is blocked, a growing command means growing force. |
| 9 | Weld limits: 60 N and 5 Nm, checked every 2 ms, immediate break | Estimates for one suction cup, not measured data. |
| 10 | Test 1 thresholds: overlap = more than 0.5 mm penetration; still = under 1 mm and 0.5 deg over 2 s | MuJoCo resting contacts always sink in slightly. |
| 11 | Layout kept as planned; the arm's rest posture has the elbow swung out sideways | The first reach check failed 0/9: with the elbow straight up, joint 6 sat at its limit. The arm could reach every pose in another posture, so the posture changed, not the layout. Now 39/39 starts pass (8 corners, centre, 30 random). |
| 12 | (User, approved after stage 1) Arm motors softened to 13.3 % of Menagerie's stiffness and damping (about 600 Nm/rad at the shoulder) | At full stiffness a blocked tool pushed at about 185 N even with a 2 mm lead cap. The softer values are close to libfranka's example gains. |
| 13 | **Lead cap: 3 mm and 2 deg** (`max_lead_pos`, `max_lead_rot`) | Upper bound: a blocked bare tool must level off below the 60 N weld limit (measured 45 N). Lower bound: normal motion must not be slowed (the script needs at most 1 mm, abrupt full-speed reversals 2 mm). The cap applies to the command the motors receive; when it acts, the unexecuted part is forgotten. |
| 14 | Commands are smoothed, with speed and acceleration feed-forward | Without it the arm lagged up to 15 mm in free motion, so any useful cap would have throttled it. |
| 15 | (User, approved after stage 1) Change to the original plan: the controller compensates for the panel's estimated weight while attached (`payload_estimate`) | The plan compensated the arm only. Holding 1 kg then used 9 mm of lead, so no cap could both carry the panel and keep blocked force under 60 N. Real Frankas offer this (`setLoad`). The panel keeps its full weight in the physics and on the weld. |
| 16 | The fixture is tested, and switches on, at the moment of release | If it fired on first touch, it would lock in a poor placement before it could be corrected. If the conditions fail, the panel falls. |
| 17 | After the weld breaks or is released, grip must be switched off and on again to re-attach | Otherwise a broken weld would silently re-attach 0.1 s later. |
| 18 | Final approach at 3 mm/s from 6 mm away; stop when the wall pushes back 2 N and the panel is within 1 mm of flush | Gives 4.8 N peak. The same script at 50 mm/s breaks the weld. |

## Known limitations

- **The payload is assumed known.** While attached, the arm controller compensates for `payload_estimate` (1 kg),
  which currently equals the true panel mass. A real robot only has an estimate. With the estimate left at 1 kg,
  the fixed-start script succeeded with 0.7 and 1.3 kg panels and failed with a 2 kg panel: the arm sags, and the
  lead cap then holds back almost every step. If panel mass is changed or randomized, decide explicitly whether
  `payload_estimate` follows it.
- **The lead cap limits steady pushing, not impact.** The bare tool driven into the wall at 30 mm/s peaked at 92 N
  before levelling off at about 45 N (369 N peak without the cap). That is above both the 60 N weld limit and the
  20 N wall-force limit. The script avoids this only by approaching at 3 mm/s (4.8 N peak); nothing in `step()`
  enforces a slow approach, so a learned policy could still hit the wall hard.
