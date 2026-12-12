# Learning MPC weights through closed-loop rollouts

A constrained linear MPC steers a Crazyflie-like quadrotor along a figure-eight (period 4 s), and
the weights of its cost are learned by gradient descent through the whole closed loop. Every
control step solves a batch of QPs, and the gradient passes through every solve of the rollout.
Only differentiable solvers are compared, all in float64, on identical batches, initial weights,
loss and optimizer:

- the condensed QP (inputs and slacks as variables, 140 variables for `N = 20`) with cuPIQP-dense
  and QPAX;
- the uncondensed OCP-QP (states, inputs and slacks, 399 variables in 21 stages) with
  cuPIQP-multistage, cuPIQP-sparse and Moreau.

Both formulations have the same solution.

## Setup

- Plant: Crazyflie-like quadrotor, state `(position, velocity, roll-pitch-yaw, body rates)`, the
  four motor thrusts as input, simulated at 0.01 s.
- MPC: the plant linearized at hover, horizon `N = 20` steps of 0.05 s. Hard motor limits; soft
  tilt, body-rate and altitude limits with linear and quadratic slack penalties.
- Learned parameters: the eight state-weight groups,
  `w = floor + weight_scale * softplus(theta)`. The initial weights are deliberately untuned.
- Loss: a fixed tracking loss of the closed-loop rollout, independent of the learned weights. The
  members of a batch differ in their starting phase on the figure-eight and a small initial
  perturbation.
- Tolerances: cuPIQP and Moreau 1e-8, at most 100 iterations. QPAX cannot certify convergence
  below about 3e-5. cuPIQP runs without Ruiz scaling and Moreau without equilibration: with
  scaling the implicit gradients of these QPs lose one to two orders of magnitude.

Configurations (`configs.py`): `debug` (a few seconds); `development` (B = 64) and
`development_b256` (B = 256), both 60 Adam steps on rollouts of 40 MPC steps; `paper` (B = 256,
100 Adam steps, rollouts of 80 MPC steps). The paper's learning figure and time breakdown use
`development_b256`; its Adam-step and HPIPM timings use `paper` with rollouts shortened to 40 MPC steps.

## Running

All results of the paper come from one script (one GPU job at a time):

```bash
bash benchmarks/reproduce_paper_diff_mpc_figure.sh
```

It runs, for the five solvers, the profiled training (`train.py --config development_b256 --profile`)
and the held-out evaluation (`evaluate.py`), then `plot_paper_learning.py` (time-breakdown table) and
`plot_paper_learning_combined.py` (learning figure), the Adam-step timings on identical QPs
(`benchmark_adam_step.py --rollout-steps 40 --freeze-weights`) and the HPIPM forward solves
(`benchmark_hpipm_forward.py --rollout-steps 40`). A single short training run, from this folder:
`python train.py --config debug --solver cupiqp`.

Plots and a MuJoCo video of a learned controller:

```bash
python visualize_tracking.py --run outputs/development_b256_cupiqp
MUJOCO_GL=egl python render_video.py --run outputs/development_b256_cupiqp
```

## Tests

```bash
python -m pytest tests
```
