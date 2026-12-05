# Reduced-order surrogates for parameterized Darcy flow

A small side project: how well can a fast surrogate model replace a Darcy-flow solver, and what limits its accuracy? I looked at three things: how the training simulations are chosen, which regression model is used, and how many POD modes are kept.

I was inspired by the work of **Prof. Dr. Denise Degen** and the Platypus paper (Hayek et al., 2026, see [References](#references)), and wanted to try related questions hands-on on a much smaller problem. This is a personal exploration, not a paper. I am a geologist (my PhD work included reservoir modelling and machine learning), I used AI tools to help write the code and the text, and every result here is only as good as the setup described below. I added a Bayesian part at the end because Bayesian methods were part of my PhD work and I wanted to see how they fit this problem. Corrections and feedback are very welcome.

## In short

1. **POD + Gaussian-process regression (POD-GPR) beats a direct neural network.** The original run showed about 8× (9.6e-4 vs 7.9e-3), but with different sampling strategies, 32 modes and a useless third input, so it was not clean. The audit (section 6) repeats it on the same 2D designs: at 96 modes POD-GPR reaches 1.3e-4, a direct NN 9.1e-3 and an NN on POD coefficients 1.5e-3 (3 designs, lightly tuned NNs).
2. **With the data and POD basis held fixed (32 modes), GPR beat five other regressors** (pressure error 1.0e-3 vs 1.7e-2 to 7.0e-2). The ANN number is not trustworthy: with a global target scale and converged L-BFGS training it reaches 1.5e-3 (section 6).
3. **More POD modes help only up to a point.** Pressure error falls until about 64 to 96 modes, then flattens at about 1.3e-4 ± 0.3e-4 (5 independent designs), where the regression, not the POD truncation, is the limit.
4. **The pattern angle controls most of the variance in mean pressure** (Sobol first-order 0.76, total 0.93). The mean log-permeability has no effect on pressure, as expected.
5. **Does surrogate error distort Bayesian inference?** Only when the measurement noise is smaller than the surrogate's own error. Then the posterior is overconfident, and modelling the surrogate error fixes most of it (section 5).

## The problem

Steady Darcy flow on the unit square, -∇·(k ∇p) = 0, with p = 1 on the left, p = 0 on the right and no flow through the top and bottom. Permeability is k = exp(μ + a·Ψ_θ(x, y)), where Ψ_θ is a fixed synthetic heterogeneity pattern rotated by an angle θ.

| Parameter | Range | Note |
|---|---|---|
| `logk_mean` (μ) | -1 to 1 | Scales k by a constant. Leaves pressure unchanged, only scales flux. |
| `logk_amp` (a) | 0.2 to 1.5 | Strength of the heterogeneity pattern. |
| `pattern_angle_deg` (θ) | 0° to 180° | Rotates the pattern. Called `logk_angle` in the sampling-study plots. |

The solver is a cell-centred finite-volume code on a 64 × 64 grid (`src/darcy.py`). The ranges are study choices, not real geological limits. Because `logk_mean` cannot change the pressure, the pressure surrogates in sections 3, 4 and 6 use only amplitude and angle. **The original sampling study (section 1) wrongly fed all three parameters, including `logk_mean`, to both models and drew 3D designs**; the audit shows this hurts (section 6). "Flux" in sections 3 and 4 means the total inflow through the left boundary, computed from the predicted pressure in the first column of cells. Section 6 shows this formula inflates flux error about 10×; flux is exp(`logk_mean`) times a function of amplitude and angle only.

## Results

### 1. Sampling strategy, and POD-GPR vs a direct neural network

I compared four ways of choosing training simulations: random, Latin hypercube (LHS), scrambled Sobol sequence, and adaptive (start from LHS points, then add batches where the POD-GPR is most uncertain). Each was used with POD-GPR and with a direct neural network (NN) that maps parameters straight to the pressure field. Training sizes were 16 to 256, with 3 repeats each. The configurations chosen on validation data were refitted and tested on 256 held-out cases. Figure 1 shows the validation error.

![Figure 1](figures/validation_error_vs_samples.png)

**Figure 1.** Validation error (mean ± SD of 3 runs) against the number of full-order training solves, for each sampling strategy. Left: POD-GPR. Right: direct NN.

- **POD-GPR needs far fewer simulations.** At 128 solves it is at 3e-3 to 1.2e-2, while the NN is still at 4e-2 to 6e-2.
- **At 256 solves, random, LHS and adaptive sampling are indistinguishable** for POD-GPR (all about 1.0 to 1.1e-3). Sobol sampling was erratic (individual runs: 8.7e-4, 5.5e-3 and 1.8e-2). The audit traces the erratic Sobol runs to the 3-input setup: with 2D designs Sobol is the most stable at 256 solves.
- **Adaptive sampling had the lowest mean error at 32, 64 and 128 solves**, but with 3 repeats and overlapping spread this is a hint, not a result. I did not re-run adaptive sampling in 2D.

The final models were then tested on 256 held-out cases (table below and Figure 2).

| Model | Sampling (picked on validation) | Training solves | POD modes | Test rel. L2 (global) | Worst test case |
|---|---|---|---|---|---|
| POD-GPR | LHS | 256 | 32 | 9.58e-4 | 3.76e-3 |
| Direct NN | Sobol | 256 | - | 7.92e-3 | 3.21e-2 |

![Figure 2](figures/sampling_final_test_parity.png)

**Figure 2.** Surrogate vs full-order pressure on the 256 test cases. Left: POD-GPR. Right: direct NN.

For POD-GPR the largest pointwise error on any test case is about 0.008 on a pressure range of 0 to 1. Figure 3 shows that worst case: the error is made of smooth patches of alternating sign, not random noise.

![Figure 3](figures/worst_case_pressure_error.png)

**Figure 3.** POD-GPR pressure error (surrogate minus full-order) for the worst test case. Positive and negative patches alternate; the largest magnitude is about 0.008.

**Caveats (now partly resolved).** The final models used different sampling strategies (LHS vs Sobol), both were given the irrelevant `logk_mean` input, and POD-GPR used 32 modes, where truncation dominates. Section 6 repeats the comparison cleanly. The sampling sweep above was run with 3 repeats and 3D designs, and its raw data archive was lost, so treat Figure 1 and this table as the original, superseded run; the 2D re-run in section 6 replaces its conclusions.

### 2. Which parameters matter for mean pressure?

Sobol indices of the domain-averaged pressure, computed on the final POD-GPR surrogate with independent uniform inputs over the ranges above (4096 base samples, 200 bootstrap resamples).


| Parameter | First-order | Total-order |
|---|---|---|
| `logk_mean` | ≈ 0 | ≈ 0 |
| `logk_amp` | 0.070 ± 0.021 | 0.243 ± 0.020 |
| `pattern_angle_deg` | 0.758 ± 0.043 | 0.935 ± 0.045 |

![Figure 4](figures/sobol_indices.png)

**Figure 4.** First- and total-order Sobol indices of mean pressure with 95% bootstrap intervals (4096 base samples). In the plot the angle is labelled `logk_angle`.

Figure 4 shows the same numbers. The angle dominates. For the amplitude, the total-order index is much larger than the first-order one, which points to interaction with the angle. The zero for `logk_mean` is a sanity check, not a finding. The intervals reflect Sobol sampling only, not surrogate error, and the analysis covers mean pressure, not flux.

### 3. Six regression families on a shared POD basis

Section 1 changed the model and the sampling at the same time, so here I held everything else fixed: the same 256 training cases, the same POD basis (32 modes, again from the 99.99% energy rule), the same test set, and hyperparameters chosen on validation data only.

| Regression | Pressure rel. L2 | Flux rel. L2 |
|---|---|---|
| **GPR (RBF)** | **1.0e-3** | **1.17e-2** |
| Thin-plate spline | 1.65e-2 | 4.10e-2 |
| Multiquadric RBF | 2.07e-2 | 9.25e-2 |
| ANN* | 2.22e-2 | 5.37e-2 |
| Tensor cubic B-spline | 5.84e-2 | 2.13e-1 |
| Polynomial (Ridge) | 7.04e-2 | 2.49e-1 |

Figure 5 shows predicted against true pressure for each regressor, and Figure 6 where in the domain the errors occur.

![Figure 5](figures/regression_final_test_parity.png)

**Figure 5.** Surrogate vs full-order pressure on the test set for each of the six regressors.

![Figure 6](figures/final_spatial_error_maps.png)

**Figure 6.** Mean absolute pressure error over the test cases, for each regressor. Each panel has its own colour scale, so compare the colour-bar values, not the colours: the GPR maximum is below 0.001, the polynomial and B-spline maxima are about 0.05. For the other regressors the errors are largest in the upper part of the domain.

At 32 modes the GPR error is mostly POD truncation (9.9e-4), not regression (1.4e-4). For the other five families nearly all of the error is regression error. \* The ANN stopped at its iteration limit (2500) without converging, and its loss weighted every POD coefficient equally. Re-trained with one global scale and L-BFGS it converges to 1.5e-3 (section 6), so the ANN row above is superseded.

### 4. How many POD modes?

With the regression fixed to RBF-GPR and the same data at every step, I varied the number of retained POD modes and split the test error into POD truncation (what the basis cannot represent) and regression error (what the GPR gets wrong inside the basis).

| POD modes | Pressure error | Truncation part | Regression part | Flux error | GPR fit time |
|---|---|---|---|---|---|
| 8 | 1.57e-2 | 1.57e-2 | 1.2e-4 | 1.09e-1 | 6 s |
| 32 | 1.00e-3 | 9.9e-4 | 1.4e-4 | 1.17e-2 | 24 s |
| 64 | 1.77e-4 | 9.6e-5 | 1.5e-4 | 1.09e-3 | 58 s |
| 96 | 1.57e-4 | 2.6e-5 | 1.5e-4 | 7.8e-4 | 73 s |
| 128 | 1.57e-4 | 7.0e-6 | 1.6e-4 | 7.6e-4 | 85 s |
| 255 | 1.57e-4 | 4.9e-7 | 1.6e-4 | 7.6e-4 | 154 s |

![Figure 7](figures/pressure_error_vs_pod_rank.png)

**Figure 7.** Held-out pressure error against POD rank, split into POD truncation and regression error.

![Figure 8](figures/flux_error_vs_pod_rank.png)

**Figure 8.** Held-out flux error against POD rank.

In Figure 7, the error falls quickly up to about 64 modes, while truncation dominates. From about 96 modes on, the total is flat at about 1.6e-4 because regression error has become the limit, and extra modes only add cost: fit time roughly doubles from 96 to 255 modes, and prediction time per case grows about 5×. The validation errors for 96 to 255 modes are nearly identical (8.0 to 8.1e-5), so I would call 96 a practical knee **for this 256-sample design**, not a general optimum.

Flux error (Figure 8) flattens too, at about 7.6e-4, but it is 5 to 12× larger than the pressure error at every rank. This is a property of the flux formula, not a solver bug (section 6): the mean flux over interior faces is about 10× more accurate.

### 5. Using the surrogate for Bayesian inference

The earlier sections measure surrogate error as a field error. Here I ask a practical question: if you use the surrogate to infer parameters from noisy data, does its error bias or over-sharpen the answer? I chose this because Bayesian inference is where I have the most experience, and it turns the rank findings into a downstream test.

The numbers below are from one full run of `src/bayesian_inversion.py` (random seed 20261112).
**Setup**
- Unknowns: `logk_amp` and `pattern_angle_deg`, uniform prior over the ranges above. `logk_mean` is left out because pressure does not depend on it.
- Data: pressure at 36 sensors from the **full solver** plus Gaussian noise of known size, so the true parameters are known.
- Posteriors by MCMC, for POD ranks 8, 32 and 64 (same GPR, 256 training solves):
  - **full solver**: the exact reference posterior
  - **surrogate, naive**: the surrogate is treated as exact
  - **surrogate, with discrepancy**: the surrogate's error at the sensors is modelled as extra Gaussian noise, estimated from the validation cases
- Checks: three case studies compared with the full-solver posterior, and a calibration test over 100 truths drawn from the prior (how often the truth lies inside the 90% posterior region).

Figure 9 shows example posteriors and Figure 10 the calibration test.

![Figure 9](figures/fig2_case_posteriors.png)

**Figure 9.** Posterior regions (50% and 90%) for three true parameter sets and three noise levels, POD rank 32.

![Figure 10](figures/fig5_calibration_coverage.png)

**Figure 10.** Share of 100 truths inside the 90% posterior region, by POD rank and noise level. Target is 0.90.

**What I saw**
- **The surrogate matters once noise is below its error.** At the sensors the rank-32 surrogate has an RMS error of about 5e-4. At noise 3e-3 and above, naive and full-solver posteriors are close (naive coverage 88 to 89%). Around 1e-3 the naive one starts to drift (82%).
- **Rank 32, noise 1e-4: the naive posterior is overconfident.** The truth was inside its 90% region for only 17% of truths, and posterior means were shifted by several reference standard deviations. With the discrepancy model coverage was 92%.
- **Rank 8 is overconfident for all but the largest noise.** Naive coverage was 1% to 24% at noise 1e-4 to 1e-3. The discrepancy version is then too cautious (98 to 100% coverage at noise 3e-3 and below).
- **Rank 64: the surrogate error is below the noise** for noise of 3e-4 and above, and both versions agree there (coverage 0.85 to 0.91). At noise 1e-4 they differ (naive 0.76, discrepancy 0.86).
- **The price of the discrepancy model is width.** At the smallest noise its posteriors are about 3× wider than the full-solver one. That is honest about the surrogate, but it also shows the limit of what this surrogate can resolve.

### 6. Audit of the first version (added after review)

I re-checked the study and re-ran the key comparisons (`src/audit_v1.py`, `src/audit_v1_extra.py`, outputs in `results/audit_v1/`). Every replicate uses its own 2D Latin hypercube design (256 train, 128 validation, 256 test) and all models in a replicate share the data. The solver was also rewritten with array operations (same discretization, results agree to 3e-14).

![Audit rank curve](figures/audit_rank_curve_and_flux.png)

**Figure 11.** Left: pressure error against POD rank over 5 independent designs (mean ± SD). Right: pressure and flux error, with flux computed two ways.

- **Error floor across designs.** At 96 to 128 modes the test error is 1.29e-4 ± 0.34e-4 (validation 1.45e-4 ± 0.52e-4), so the 8e-5 vs 1.6e-4 gap in section 4 is within design-to-design scatter. At 32 modes the error is 9.7e-4 ± 0.5e-4, at 64 modes 1.5e-4.
- **Flux.** The left-boundary inflow equals the solver's flux exactly, and every interior face carries the same flux for the true field (to 1e-13). The error comes from the half-cell stencil: the pressure drop in the first cell column is only about 0.007, so small pressure errors are strongly amplified. Averaging the flux over all interior faces gives 9.9e-4 at 32 modes and 1.0e-4 at 96 modes, against 1.0e-2 and 1.0e-3 for the boundary formula. A direct GPR for log flux over amplitude and angle (flux = exp(`logk_mean`) times a function of the two) reaches 7.9e-5 ± 3.6e-5. Individual interior faces alone are not better (about 7e-3 at 32 modes); the gain comes from averaging.
- **Clean POD-GPR vs NN.** Same 2D LHS data, same test set. At 96 modes POD-GPR: 1.3e-4. NN on 96 POD coefficients with one global target scale and L-BFGS: 1.5e-3 ± 0.5e-3. Direct NN on the full field: 9.1e-3 ± 2.3e-3 (NN rows: 3 designs, only light tuning, scikit-learn MLPs).
- **ANN in the six-regressor study.** On the original design at 32 modes: the original setting (Adam, 2500 iterations, each coefficient standardized separately) gives 2.3e-2 and did not converge; 20000 Adam iterations give 1.5e-2; one global target scale gives 2.7e-3; L-BFGS with a global scale and 128 x 128 units converges to 1.5e-3. At 32 modes about 1e-3 of that is truncation.
- **Sampling strategy, 2D designs, 6 repeats** (POD-GPR, rank min(32, N-1), validation error, `figures/audit_sampling_2d.png`). At 256 solves: random 1.03e-3 ± 0.03e-3, LHS 9.8e-4 ± 0.4e-4, Sobol 8.9e-4 ± 0.14e-4. At 64 and 128 solves Sobol is still the most variable (up to 2.1e-2 at 64). So the old erratic Sobol runs were not a property of Sobol sampling as such: with 3-input designs at 128 solves, validation error was 4e-3 (LHS) and 2.5e-2 (Sobol) on average over 4 repeats, against 1.4e-3 and 1.8e-3 with 2 inputs. The 2D projections of the 3D designs are not worse in space-filling terms, so the cause is the irrelevant third input in the GPR, not the design geometry. At 256 solves all strategies are dominated by 32-mode truncation, so the differences are small.
- **GPR intervals.** Raw coefficient-space coverage was 83.1% (nominal 90%) and 87.2% (nominal 95%) at 32 modes, 80.2% and 84.7% at 128 modes. Multiplying the predictive sd by a factor chosen on validation (1.42 at 32 modes, 1.57 at 128) gives 90.8% / 95.3% and 90.5% / 95.3% on test. The integrated sd ranks cases by true error with Spearman 0.85 (32 modes) and 0.89 (128 modes).

![Audit sampling sweep](figures/audit_sampling_2d.png)

**Figure 12.** Validation error of POD-GPR against the number of training solves for random, LHS and Sobol designs in the two active inputs (mean ± SD of 6 repeats).

- **Bayesian residual model.** At the 36 sensors (rank 32, 384 validation and test cases) the surrogate residuals have excess kurtosis 4.1 and 97% of sensors reject normality (Shapiro-Wilk, 5%). The residual RMS varies 2.3× across 3 x 3 cells of the parameter box and is largest at high amplitude (7 to 9e-4 against about 4e-4). The single global Gaussian discrepancy is therefore a real simplification. I did not re-run longer MCMC chains.

## Version 2: fracture channels

A second study adds high-permeability fracture channels (number, length, orientation, contrast) and tests the same recipe, a flux surrogate and a calibrated trust flag with fallback to the full solver. Result in one line: POD-GPR reaches about 2e-2 (256 solves) to 1.5e-2 (512 solves) pressure error, roughly 100 times worse than version 1, and has no clear edge over an NN on POD coefficients. Pressure-derived flux fails and a direct flux surrogate has about 10% error. The conformal bound has correct coverage, but the trust flag only helps at loose tolerances. Details, numbers and limits: [docs/v2_fractures.md](docs/v2_fractures.md).

![Version 2 results](figures/v2_fractures_error_and_trust.png)

**Figure 13.** Left: version 2 pressure error against POD rank for 256 and 512 training solves (solid: total, dashed: truncation, dotted: regression). Right: share of trusted cases that exceed the tolerance, for the conformal trust flag and for random flagging with the same share.

## What this does not show

- The ranges and the synthetic heterogeneity pattern are not tied to a real formation. The problem is steady, scalar and isotropic.
- Everything uses one 64 × 64 grid, so mesh independence is not tested.
- Sections 3 and 4 each use a single train/test split. Section 6 repeats the rank curve on 5 designs (floor 1.29e-4 ± 0.34e-4); the six-regressor comparison and the NN comparison were not fully repeated (NN rows: 3 designs). All designs have 256 training solves, so a training-size dependence is untested.
- The Sobol indices cover mean pressure only and carry no surrogate-training uncertainty.
- GPR uncertainty intervals were checked in POD-coefficient space only, and they under-covered (about 82.5% for a nominal 90% and 86.9% for a nominal 95%; 83% and 87% over 5 designs). A scale factor chosen on validation fixes this on test; I did not test it under a change of design.
- The Bayesian test uses synthetic data from the same solver, known i.i.d. Gaussian noise and one fixed training set. It says nothing about real measurements or model misfit. With 100 truths per setting, coverage values are only good to about ±0.06.
- The discrepancy model uses one Gaussian covariance for the whole parameter box, although the sensor residuals are heavy-tailed and vary 2.3× across the box (section 6). The reference chains are short (R-hat at most 1.03, effective sample size at least about 220 in my run).
- Summary tables of the original sampling study are included, but its raw data archive was not preserved, so its exact numbers cannot be reproduced. The 2D re-run in section 6 is fully reproducible but does not include adaptive sampling.

## Ideas for future work

1. **Training size vs POD rank.** Is the ~1.6e-4 floor a data limit? Try 128 to 768 training samples at 96 and 128 modes with RBF-GPR, and track truncation error, regression error, flux error and cost. *This is the next experiment I would run.*
2. **Regression families at higher rank.** Does GPR stay best at 96 modes? Re-running the sampling comparison with more modes would also show how much of section 1 was truncation.
3. **Flux.** Answered in section 6: the boundary formula amplifies pressure error. Remaining: a flux estimator that is accurate and also conservative for fractured fields (see version 2).
4. **Adaptive sampling.** Does uncertainty-driven sampling reach the same accuracy with fewer solves at equal budget? My 3-repeat sweep hints at it but is too noisy to say.
5. **Mesh generalization.** Train at 32 × 32 or 64 × 64 and test at 128 × 128.
6. **Better Bayesian treatment.** Let the surrogate-error model vary with the parameters (for example a GP on the residuals), use the GPR's own predictive variance, repeat over several training designs, and try a harder inverse problem with more than two unknowns or less informative data.
7. **Bayesian sensitivity analysis.** Propagate the GPR posterior into the Sobol indices to get intervals that include surrogate uncertainty, which section 2 lacks.
8. **Surrogates that say when they are unreliable.** Building an MCP server that exposes models as tools for AI agents suggested a surrogate that reports when its prediction cannot be trusted, so an agent can decide to use the fast prediction or to run the full solver. Version 2 contains a first version of this: a calibrated error bound from the GP standard deviation (split conformal prediction) and a fallback rule to the full solver. It has correct coverage but is a weak ranking signal in the fracture case. Open questions: a better error indicator (for example a reduced-basis error estimator), checks under a change of design, and testing the full agent loop with the MCP server.

If any of these overlap with your work, I would be happy to talk.

## Repository

```
src/
  darcy.py                         finite-volume solver
  sampling_surrogate_study.py      sampling study, POD-GPR vs NN, Sobol analysis
  experiment_a.py                  six-regressor comparison
  pod_rank_sensitivity.py          POD-rank sweep
  bayesian_inversion.py            Bayesian inference with the surrogate
  fractures.py, v2_study.py        version 2: fracture channels
  audit_v1.py, audit_v1_extra.py   audit of version 1 (repeated designs, flux, ANN, coverage, residuals)
  smoke_test.py                    quick workflow check (not research results)
docs/
  technical_report.md              longer report with all tables
  limitations_and_reproducibility.md
results/
  initial_surrogate_investigation/
  regression_comparison/
  pod_rank_sensitivity/
  bayesian_inversion/
figures/
archive/
  all_concatenated_scripts.py      old concatenation of the scripts, kept for reference only
```

Run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PYTHONPATH=src                # PowerShell: $env:PYTHONPATH = "src"
python src/smoke_test.py             # optional: reduced run of the regression comparison
python src/sampling_surrogate_study.py   # writes corrected_surrogate_results/
python src/experiment_a.py               # writes experiment_a_results/
python src/pod_rank_sensitivity.py       # writes pod_rank_sensitivity_results/
python src/bayesian_inversion.py         # writes bayesian_inversion_results/ (about 20 min on 2 CPUs)
python src/bayesian_inversion.py --quick # short check of the workflow
python src/audit_v1.py gpr --rep 0       # audit: repeat for --rep 0..4, then nn, then aggregate (see script header)
```

The sampling study needs `SALib` for the Sobol analysis. Smoke-test runs use coarse meshes and few samples. They are a software check only, and none of the numbers above come from them.

## Related work

Platypus (Hayek et al., 2026) builds surrogates with the non-intrusive reduced-basis method: POD for the basis, then Gaussian-process regression or a neural network for the coefficients, with a POD energy threshold, Latin hypercube sampling and Sobol analysis via SALib. This repository is a small, Darcy-flow version of the same recipe, written independently with a finite-volume solver, and it is not a reproduction of their package. The Platypus outlook mentions adaptive sampling and low-discrepancy sequences as possible extensions, which section 1 tries on the toy problem.

## References

Hayek, J. N., Cacace, M., Faber, M., Gruzdeva, Y., and Degen, D.: Platypus: a Python package for automated surrogate-assisted analysis of process-based simulations via the non-intrusive reduced-basis method, Adv. Geosci., 68, 1–11, https://doi.org/10.5194/adgeo-68-1-2026, 2026.

## Contact

Hasan, Berlin · hasan.alatrash87@gmail.com
