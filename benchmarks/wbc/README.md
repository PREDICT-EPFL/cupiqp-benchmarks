# G1 whole-body control QPs

Inverse-dynamics whole-body control (WBC) QPs of the 29-DoF Unitree G1 along LAFAN1 motions
retargeted to the G1 (running, sprinting, jumping, fighting, dancing). Each trajectory frame gives
one QP. The QPs are a solver benchmark, not a closed-loop controller: every QP is evaluated at the
reference state of its frame.

## Data

The motions are the G1 split of the
[LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
(30 Hz). The data is CC BY-NC-ND 4.0 and is not redistributed: download it and generate the QPs
locally:

```bash
bash benchmarks/wbc/generate_data.sh    # runs download_lafan1.py, then generate_wbc_problems.py
```

The generator:

- loads each clip into the floating-base G1 model of `robot_descriptions` (Pinocchio) and checks
  the joint order by name;
- estimates the reference velocities and accelerations with a Savitzky-Golay filter on tangent-space
  velocities, and drops the clip ends and frames with unreliable derivatives;
- infers the foot contacts from the sole height and speed with hysteresis (left support, right
  support, flight, double support);
- builds one QP per frame and solves it with Clarabel in float64 as the reference; infeasible
  frames are reported and dropped.

## QP

One formulation covers every contact mode, so a batch can mix modes without changing the
dimensions or the sparsity pattern. The 76 variables are `z = (ddq, tau, lambda_L, lambda_R)`:
35 generalized accelerations, 29 joint torques and the two 6D sole wrenches.

- Equalities (47): the rigid-body dynamics `M ddq + h = S' tau + sum_i J_i' lambda_i`, and per foot
  the contact acceleration `J_i ddq + dJ_i v = 0`, or `lambda_i = 0` for a foot in the air.
- Inequalities: per sole, the 10 rows of the linearized friction pyramid (`mu = 0.7`), the
  center-of-pressure limits and the torsion limit; as variable bounds, the torque limits, the
  next-step joint velocity, position and acceleration limits, and `fz >= 0`.
- Cost: weighted least-squares tracking of the center of mass, base orientation and height, swing
  feet, torso and joint accelerations, plus regularization of the torques and wrenches.

## Benchmark

The WBC QPs are benchmarked with the IK runner as robot `g1_wbc` (see the top-level README).

## Forces and torques along a motion

`wbc_trajectory.py` solves consecutive frames of one clip as one batch with cuPIQP and keeps the
contact wrenches, `plot_wbc_trajectory.py` plots the contact forces and the knee and ankle torques
(the paper figure uses `--compact`), and `render_wbc_video.py` renders a MuJoCo video with the
contact forces.

```bash
python benchmarks/wbc/wbc_trajectory.py --clip sprint1_subject2 --start-time 118 --duration 10
python benchmarks/wbc/plot_wbc_trajectory.py benchmarks/wbc/results/trajectory_sprint1_subject2.npz --compact
bash benchmarks/wbc/render_all_motions.sh          # all of the above for several clips
```
