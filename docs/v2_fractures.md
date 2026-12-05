# Version 2: surrogates for Darcy flow with fracture channels

Version 2 asks whether the POD-GPR recipe of version 1 survives a stimulation-relevant feature: a few high-permeability fracture channels. It is a small, honest study, and the main result is that it works much less well than in version 1.

## Setup
- Same solver, 64 x 64 grid and boundary conditions as version 1 (p = 1 left, p = 0 right, no flow top and bottom). Permeability is the v1 background pattern (angle 0, mean 0) plus smooth fracture channels, fracture log10 contrast c above the matrix (`src/fractures.py`).
- Five inputs: background amplitude (0.2 to 0.8), number of fractures (1 to 3, fixed template centres), length (0.3 to 0.9), orientation (0 to 180 degrees), log10 contrast (1 to 3). Fracture width is fixed at 1.5 cells, except in the sharpness test.
- Regression inputs: amplitude, number, length, contrast, and (cos 2 phi, sin 2 phi) for the orientation, because 0 and 180 degrees are the same fracture. Without this encoding the error was about twice as large (one design: 5.0e-2 vs 2.4e-2).
- Surrogates: POD (training snapshots only) with one RBF-ARD Gaussian process per coefficient (one optimizer start); NN on POD coefficients (one global target scale, L-BFGS, width picked on validation); direct NN on the field (as in v1).
- Designs: 3 independent Latin hypercube designs, each with 256 or 512 training solves, 128 calibration (validation) cases and 256 test cases. Scripts: `src/v2_study.py`; results: `results/v2_fractures/`; figure: `figures/v2_fractures_error_and_trust.png`.

## Results (mean over 3 designs; rank 64 unless stated)
| Quantity | 256 training solves | 512 training solves |
|---|---|---|
| Pressure error, test | 2.3e-2 +- 0.3e-2 | 1.5e-2 +- 0.3e-2 |
| of which POD truncation | 5.6e-3 | 4.9e-3 |
| of which regression | 2.2e-2 | 1.45e-2 |
| Median / 99th percentile / worst case error | 1.0e-2 / 7.6e-2 / 1.1e-1 | 6.2e-3 / 5.9e-2 / 8.0e-2 |
| Modes for 99.99% of snapshot energy | about 120 | about 162 |
| Flux from predicted pressure, boundary formula | 160 to 190% error | 160 to 190% error |
| Flux from predicted pressure, interior-face mean | 50% error | 32% error |
| Flux, direct GP on log flux | 11.3% +- 1.2% | 9.4% +- 4.6% |
| Coverage of 90% conformal bound (pressure / flux) | 90.5% / 90.6% | 90.0% / 90.0% |

- **POD is much harder than in version 1** (99.99% of the energy needs about 120 modes instead of 32), and the regression error, not truncation, dominates at every rank tested. More data helps (2.3e-2 to 1.5e-2), but not fast.
- **Error grows with difficulty.** At 256 solves the median error is 8.4e-3, 1.0e-2 and 1.2e-2 in the lowest, middle and highest contrast tercile, and 6.8e-3, 1.0e-2 and 1.4e-2 for 1, 2 and 3 fractures.
- **Sharper features need more modes, but were not harder to regress** (one design, 200 training solves, 32 modes): widths of 1, 2 and 3 cells need 119, 102 and 90 modes for 99.99% energy; the error at 32 modes was 2.5e-2, 2.8e-2 and 2.9e-2.
- **Flux.** The pressure-derived flux formulas that worked in version 1 fail here, because fracture faces carry large flux from small pressure differences. A direct scalar surrogate for log flux is the only usable route, at roughly 10% error.
- **POD-GPR vs NN.** At 256 solves: POD-GPR 2.3e-2, NN on 64 POD coefficients 2.25e-2 +- 0.11e-2, direct NN 3.3e-2 +- 0.4e-2 (2 designs). The clear GPR advantage of version 1 does not appear here.
- **Trust flag with fallback to the full solver.** Calibration: a split-conformal bound on the field error, using the integrated GP standard deviation as scale and the 128 calibration cases. Coverage matches nominal. As a ranking signal the standard deviation is weaker than in version 1 (Spearman with the true error 0.50 at 256 solves, 0.41 at 512; v1: 0.85 to 0.89). With a relative tolerance of 5%, the rule trusts 80% (256) and 95% (512) of test cases, and 2.0% and 1.0% of the trusted cases exceed the tolerance (random flagging with the same share: 4.1% and 1.7%). At 2%, it trusts 24% and 50% and 8.0% and 4.8% exceed the tolerance (random: 25% and 12%). At 1% it trusts only 3% and 14%.
- **Cost.** Prediction takes 0.4 to 1.0 ms per case against about 10 ms for the full solver on this 64 x 64 grid, so the speed-up is only about 10 to 25 times, because the problem is tiny. GP fitting takes 14 s (256 solves) and 81 s (512 solves).

## What this does not show
- Steady, scalar, isotropic, 2D flow on one 64 x 64 grid. No mesh refinement, so the sharp-feature results may partly reflect the grid.
- Fracture centres come from a fixed template and the width is fixed (except in the sharpness test), so this is not a general fracture network. Fractures are not hydraulically coupled to a well, and "flux" is the total left-to-right throughput, a crude stand-in for productivity.
- Only POD ranks up to 64 were tested, so the truncation floor is not reached. Only 256 and 512 training solves, 3 designs, one optimizer start per GP, lightly tuned scikit-learn NNs (direct NN: 2 designs). A larger training set, a nonlinear reduction, or a better flux model could do better; I did not test them.
- The conformal guarantee is marginal over cases drawn from the same design distribution. It says nothing about fracture layouts outside the template or the parameter box, and the sd is a fairly weak ranking signal here.
- Synthetic data from the same solver; nothing here relates to a real reservoir or to a specific stimulation project.
