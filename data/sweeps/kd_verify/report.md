# Kd verification — BigFoot sim (72 runs)

**Code:** commit `30cc8d5`, committed `test_sim_sweep.run_single_trial`, `Bigfoot/scene.xml`. Nothing in the repo was edited. Uncommitted at run time: `test_sim_closedloop.py` START_AMP_MULT 1.31→1.7 (unused), regenerated .pkl/.png files, and the untracked overnight script `sweep_hw_compare.py` (unused).

**Criteria:** FALL = committed rule (torso z < 0.5 m, or tilt > 55° for 0.5 s). Otherwise WALK if net displacement on the gait-onset heading (⟂ hip axis) is ≥ 0.2 m, else STAND.

**FOOT_Y = −0.023 moves the feet 2.3 cm backward.**

| Amp | Kd 8.2 | Kd 5 | Kd 3.2 |
|---|---|---|---|
| 40° | WALK, 2/6 walk | FALL, 0/6 | FALL, 0/6 |
| 43° | WALK, 1/6 | FALL, 0/6 | FALL, 0/6 |
| 45° | WALK, 2/6 | STAND*, 0/6 | FALL, 0/6 |
| 47° | WALK, 1/6 | WALK, 1/6 | FALL, 0/6 |

Each cell gives the nominal outcome, then how many of the 6 runs walked.

- **Kd 8.2:** the nominal runs walk at all four amplitudes, so the paper reproduces. Only 6/24 runs survive the perturbations.
- **Kd 5:** the nominal reversal matches the overnight sweep. It does not hold under perturbation: 23/24 runs fall, mostly in the first stride.
- **Kd 3.2:** 24/24 FALL.
- **No crashes, NaNs or MuJoCo warnings.**

**Surprises**
1. The outcome is knife-edge. At 45°/Kd 8.2, +0.05° pitch falls and −0.1° walks.
2. *The "STAND" is circular walking: 11.9 m of path, net yaw −172°.
3. The committed `Forward_Progress` uses torso x, which is the hip axis, so it measures sideways motion.
4. Sim speed is 0.46–0.78 m/s; hardware is 0.06–0.20 m/s.
5. This run used 0.53 Hz; `test_sim_closedloop.py` has 0.524 Hz.

**Alt text:** Dot grid of simulated gait outcomes for Kd 8.2, 5 and 3.2 at 40–47° commanded amplitude, six runs per cell, alongside hardware (walked at 40–45°, 0/6 at 47°); only Kd 8.2 nominal runs walk at every amplitude, and most perturbed runs fall.
