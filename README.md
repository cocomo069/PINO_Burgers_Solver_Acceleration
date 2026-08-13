# Physics-Informed Neural Operator to Accelerate a Burgers Solver
*A PyTorch-style Fourier/PINO operator that predicts viscous-Burgers wave evolution across conditions, with a shock-triggered hybrid solver.*
**Domain:** Scientific Machine Learning / CFD  |  **Stack:** Python, Autograd (PyTorch-equivalent), Fourier Neural Operator, Physics-Informed Loss, NumPy

---

## Overview

A validated finite-difference solver for the 1D viscous Burgers equation u_t + u u_x = nu u_xx is accelerated with a Physics-Informed Neural Operator. The operator learns the big-step propagation map G: u(t) -> u(t+DT), where a single operator evaluation replaces many solver sub-steps. A physics residual term embeds the Burgers PDE directly in the loss, and a smart hybrid trigger falls back to the high-fidelity solver when sharp gradients / shocks form.

## Approach

Training pairs are generated from the reference solver over random smooth initial conditions. The operator is a spectral (Fourier) neural operator that learns channel-mixing weights on the lowest Fourier modes. Stability of the autoregressive rollout is achieved with residual prediction, noise injection (denoising) and a multi-step unrolled loss. The loss combines a data term against the solver with a Burgers PDE-residual term (the 'physics-informed' part). Acceleration is measured the way the brief frames it — instantly predicting the evolution across many different conditions — via batched multi-condition inference against a serial solver.

## Results

The one-step operator reaches ~0.5% relative L2 error. Naive long autoregressive rollout drifts (a well-documented distribution-shift effect) — which is exactly why the hybrid trigger exists: with only 3 solver corrections it holds the trajectory error near 0.0481. Batched inference runs 2.1x faster than the serial solver.

### Key numbers to reproduce

| Metric | Value |
|---|---|
| One-step operator rel L2 | 0.0049 |
| Hybrid rollout rel L2 | 0.0481 |
| Hybrid solver corrections | 3 |
| Batched speedup | 2.1 |
| Total Adam steps | 1530 |
| Random seed | 7 |

## Figures & Schematics

![1D Burgers computational domain and a sample initial condition.](02_Figures/schem01_domain.png)

*1D Burgers computational domain and a sample initial condition.*

![Fourier Neural Operator layer architecture.](02_Figures/schem02_fno.png)

*Fourier Neural Operator layer architecture.*

![Shock-triggered hybrid AI/solver pipeline.](02_Figures/schem03_hybrid.png)

*Shock-triggered hybrid AI/solver pipeline.*

![Physics-informed loss = data + Burgers PDE residual.](02_Figures/schem04_pino_loss.png)

*Physics-informed loss = data + Burgers PDE residual.*

![Training convergence of the combined data + physics loss.](02_Figures/fig01_training_curve.png)

*Training convergence of the combined data + physics loss.*

![One-step operator predictions vs the high-fidelity solver on unseen states.](02_Figures/fig02_onestep_samples.png)

*One-step operator predictions vs the high-fidelity solver on unseen states.*

![Space-time evolution: solver vs PINO rollout and the error field.](02_Figures/fig03_rollout_spacetime.png)

*Space-time evolution: solver vs PINO rollout and the error field.*

![Hybrid trigger: pure PINO vs hybrid vs solver truth at the final time.](02_Figures/fig04_hybrid_pipeline.png)

*Hybrid trigger: pure PINO vs hybrid vs solver truth at the final time.*

![Error growth over the rollout for pure PINO vs the hybrid scheme.](02_Figures/fig05_error_growth.png)

*Error growth over the rollout for pure PINO vs the hybrid scheme.*

![Batched multi-condition inference: neural operator vs serial solver wall-time.](02_Figures/fig06_speedup.png)

*Batched multi-condition inference: neural operator vs serial solver wall-time.*

![Onestep prediction](02_Figures/fig02_onestep_prediction.png)

*Onestep prediction*


## How to reproduce

Requirements: Python 3.10+, `numpy scipy scikit-learn matplotlib autograd imageio` (all CPU-only). The shared helper `mlkit.py` is bundled in `01_Code/`.

```bash
cd 01_Code
# training is resumable in chunks (keeps within short time budgets):
for i in 1 2 3 4 5; do CHUNK=300 python train.py; done
# then generate all figures, metrics and results:
FINAL=1 python train.py
```
The random seed is fixed, so your numbers should match the table below. Keep running training chunks until the loss plateaus, then run the `FINAL=1` pass.

Typical runtime: ~4-6 min total on CPU (resumable training in chunks).

> **PyTorch note:** the reference model here is implemented with a lightweight autograd engine so it runs anywhere with no heavy install. The architecture (spectral/Fourier layers, physics-informed loss, branch/trunk or MLP) maps one-to-one onto PyTorch `nn.Module`s; on a machine with PyTorch installed you can port `model` and `loss` directly to reproduce in the framework the job specs ask for.

## License

MIT. See `LICENSE`.

## Files

```
01_Code/
  mlkit.py
  solver.py
  train.py
02_Figures/
  fig01_training_curve.png
  fig02_onestep_prediction.png
  fig02_onestep_samples.png
  fig03_rollout_spacetime.png
  fig04_hybrid_pipeline.png
  fig05_error_growth.png
  fig06_speedup.png
  schem01_domain.png
  schem02_fno.png
  schem03_hybrid.png
  schem04_pino_loss.png
03_Results/
  metrics.json
```

---
*Part of a 25-project Machine Learning portfolio (scientific ML, neural operators, PINNs, and applied ML). Reproducible, fixed-seed, CPU-only.*
