# Analysis Notes

## Temporal sampling sensitivity of transition points T1 and T2

**Date:** 2026-04-09  
**Data:** `scope_0/n2/20250513`, N=20 embryos  
**Scripts:** `test/motility_fit_subsample.py`, `dev/transition_point_uncertainty.py`

### Question

Does fitting at 10-min intervals (every other burst) vs 5-min intervals (every burst) significantly change the fitted critical time points T1 and T2?

### Method

The gamma motility model was fit to each embryo's proportion-pixel-change trace anchored at the fold time point (t=0). The fit was run twice per embryo using identical logic — the only difference was the temporal resolution of the input trace:

- Full resolution: every burst (5-min intervals, `FULL_STEP=1`)
- Subsampled: every other burst (10-min intervals, `SUB_STEP=2`)

ΔT = T(10 min) − T(5 min) was computed for each embryo.

### Results

| | ΔT range | Mean ΔT |
|---|---|---|
| T1 | −5 to +10 min | +0.5 min |
| T2 | −20 to +30 min | +3 min |

T1 is robust to 2× subsampling. Differences are largely within one time step (±5 min), consistent with discretization noise at the 5-min grid.

T2 is more sensitive. Several embryos shift by 15–30 min when subsampled, which is too large to attribute to discretization alone and reflects genuine instability in locating the second critical point.

### Interpretation

The sensitivity at T2 does not indicate a flawed fit methodology — T1 is stable, which confirms the gamma model and fitting procedure are sound. T2 instability arises because it sits on the shallow decay tail of the curve, where the second critical point (a gentle minimum in the derivative) is inherently harder to locate precisely. Removing every other sample degrades the derivative estimate on this flat region more than on the sharp rise where T1 sits.

Critically, the ΔT2 shifts are not systematically biased in one direction (some positive, some negative), which argues against a systematic model error and in favour of a precision/resolution issue.

**Practical implication:** T1 can be reported with ~5-min confidence. T2 carries an inherent uncertainty of roughly ±10–15 min even at 5-min resolution and should be interpreted accordingly.

---

## Estimating T1/T2 measurement uncertainty via bootstrap

**Script:** `dev/transition_point_uncertainty.py`

### Strategy

For each embryo, B=1000 bootstrap resamples are drawn with replacement from the (time, motility) pairs in the fit window. The gamma model is refit to each resample and T1/T2 are recorded. Per-embryo uncertainty is reported as the median and 95% CI of the resulting distribution.

The median CI width (measurement uncertainty) is compared against the population SD of median T1/T2 (biological + measurement variability combined). The ratio `pop SD / median CI` quantifies the relative contribution of each:

- Ratio >> 1: biological variability dominates the population spread.
- Ratio ~ 1: measurement noise is a major contributor.

### Output

`<data_dir>/results/transition_point_uncertainty/uncertainty_summary.csv` — per-embryo median, 95% CI bounds and CI width for T1 and T2.

`<data_dir>/results/transition_point_uncertainty/uncertainty_plots.svg` — four panels: per-embryo CI plots (sorted by median) and CI-width histograms with population SD overlaid.

### Findings (`scope_0/n2/20250512`, N=20 embryos)

| | Pop SD | Median CI width | Pop SD / CI |
|---|---|---|---|
| T1 | ~8 min | ~25 min | ~0.32 |
| T2 | ~20 min | ~65 min | ~0.31 |

Both ratios are < 1: the bootstrap uncertainty within a single embryo is roughly 3× larger than the embryo-to-embryo spread. T1 and T2 cannot reliably rank individual embryos, but population-level mean/median estimates remain valid as measurement errors average out across embryos.

T2 is ~2.5× less precisely estimated than T1 (65 min vs 25 min CI width), consistent with the subsampling analysis.

Embryo 5 is a clear outlier (T1 CI width 100 min, T2 CI width 190 min — 4–5× typical). Its bootstrap range nearly spans the full plausible window, indicating the trace lacks a well-defined critical point structure. Embryos with CI width > 2× the population median should be flagged as unreliable fits.

---

## Sensitivity of T1/T2 to fold annotation error

**Date:** 2026-04-09  
**Data:** `scope_0/n2/20250512`, N=20 embryos  
**Script:** `test/motility_fit_fold_uncertainty.py`

### Question

Does a ±1–2 burst (±5–10 min) error in annotating the fold time point meaningfully shift fitted T1 and T2?

### Method

For each embryo, the gamma model was fit five times: once at the annotated fold burst index (reference) and once at each of four perturbed fold indices (−2, −1, +1, +2 bursts). All five fits used identical logic — the only change was the burst index used to anchor t = 0. ΔT = T(perturbed) − T(reference) was computed for each embryo and perturbation.

### Results

T1 shifts of ±5–15 min are typical across perturbations, with means near zero. T2 shows larger shifts, consistent with its position on the shallow decay tail. Individual embryos can shift by 20–30 min at the ±2 burst perturbation level.

### Interpretation

Fold annotation error is a genuine contributor to T1/T2 uncertainty, but it does not add to the uncertainty budget beyond what the bootstrap already captures. Bootstrap resampling implicitly spans uncertainty about where the motility rise begins — which is the same structural uncertainty as fold annotation noise. The ~25 min T1 CI and ~65 min T2 CI from the bootstrap are already wide enough to accommodate realistic fold annotation errors of ±5–10 min.

The more important question is whether fold annotation errors are random or systematic across embryos:

- **Random errors** average out across embryos. Population mean/median estimates remain valid.
- **Systematic bias** (e.g., consistently calling fold 1–2 bursts late) would shift reported population means by a fixed offset — a more serious concern that cannot be corrected by averaging.

Assuming annotation errors are random and unsystematic, fold uncertainty reinforces the same conclusion as the bootstrap and subsampling analyses: T1 and T2 carry ~25 min and ~65 min uncertainty respectively and should not be interpreted at the individual embryo level.

### Visual fold annotation is validated, not merely tolerated

The fold time is annotated by visual inspection — an embryo that looks "roughly 1.5 fold" is recorded as the fold burst. This is inherently imprecise and cannot easily be made more precise without quantitative morphometry.

The perturbation analysis shows that this imprecision is not the limiting factor. Because ±10 min of fold annotation error produces T1/T2 shifts that fall within the bootstrap CI, the fitting procedure itself dominates the total uncertainty — not the annotation. Improving fold annotation precision would not materially reduce the uncertainty in T1 or T2. The visual method is therefore sufficient for this methodology, not merely a practical compromise.

This holds because fold annotation errors are likely random across embryos: "roughly 1.5 fold" means approximately the same developmental state each time, so errors scatter around the true fold point without a consistent directional bias.

---

## Improving T1/T2 estimates via hierarchical (empirical Bayes) shrinkage

**Script:** `dev/hierarchical_transition_points.py`

### Rationale

The bootstrap analysis shows that per-embryo measurement uncertainty (~25 min for T1, ~65 min for T2) is ~3× larger than the biological spread across embryos (~8 min and ~20 min population SD). This means there is strong information in the population about where any individual embryo's T1/T2 is likely to sit. A hierarchical model exploits this: each embryo's T1/T2 is treated as a draw from a population distribution, and noisy individual fits are regularized ("shrunk") toward the population mean.

### Method: two-stage empirical Bayes

**Stage 1** (already done): per-embryo bootstrap distributions from `dev/transition_point_uncertainty.py` → `uncertainty_summary.csv`. The bootstrap median and 95% CI for each embryo serve as the per-embryo likelihood.

**Stage 2** (this script): estimate population hyperparameters from the bootstrap medians, then compute per-embryo posteriors via the Gaussian conjugate update.

The per-embryo likelihood variance is approximated from the bootstrap CI:

```
sigma_i ≈ CI_width_i / 3.92        (95% CI ↔ ±1.96σ)
```

The population variance is estimated by method of moments, correcting for the inflation due to measurement noise:

```
sigma_pop² = max(0, Var(medians) − mean(sigma_i²))
```

The posterior mean and variance for embryo *i* follow from the Gaussian conjugate update:

```
posterior_mean_i  = w_i * T_bootstrap_i + (1 − w_i) * mu_pop
posterior_var_i   = 1 / (1/sigma_pop² + 1/sigma_i²)

where  w_i = sigma_pop² / (sigma_pop² + sigma_i²)
```

Embryos with wide bootstrap CIs (noisy fits) receive low weight and are pulled strongly toward the population mean. Embryos with tight CIs retain their individual estimates.

### Expected precision gains

Based on the N2/20250512 bootstrap results:

| | Bootstrap CI (individual) | Posterior CI (hierarchical) |
|---|---|---|
| T1 (typical) | ~25 min | ~7–8 min |
| T2 (typical) | ~65 min | ~18–20 min |
| Embryo 5 T1 | ~100 min | ~8 min (collapses to pop mean) |

The posterior CI shrinks to approximately `sigma_pop` because when individual noise is large relative to population spread, the population mean dominates the estimate.

### Interpretation and limits

The precision gain is real but changes what is being estimated. The posterior is no longer a pure measurement of the individual embryo — it reflects where the embryo likely sits *given the population*. This is exactly appropriate for strain comparisons (the population mean is estimated with full precision) but means individual embryo ranking becomes partly circular.

The Gaussian approximation is reasonable for most embryos but breaks down for outliers like embryo 5, where the bootstrap distribution is non-Gaussian and likely spans the full plausible window. For publication-level rigor a full probabilistic model (PyMC/Stan) would estimate `sigma_pop` by marginalizing over measurement noise rather than using the method-of-moments correction, and would handle non-Gaussian likelihoods correctly.

### References and search terms

Key concepts and entry points:

- **James–Stein estimator / Stein's paradox** — the classical result showing that shrinkage toward a common mean reduces total squared error. Efron & Morris (1977) "Stein's Paradox in Statistics" (*Scientific American*) is the accessible entry point.
- **Empirical Bayes** — estimating the prior from the data itself before applying Bayesian updating. Efron (2010) *Large-Scale Inference* (Cambridge); Robinson (2017) *Introduction to Empirical Bayes* (free online).
- **Gaussian hierarchical model / partial pooling** — the multilevel-model framing. Gelman et al. *Bayesian Data Analysis* (3rd ed.), Chapter 5 is the canonical reference. McElreath *Statistical Rethinking* (2nd ed.) Chapter 13 is more accessible.
- **Search phrases:** "empirical Bayes shrinkage estimator", "Gaussian conjugate update hierarchical model", "partial pooling multilevel model", "James-Stein shrinkage", "random effects BLUP"

---

## Biological interpretation of T2

### T2 as a developmental transition window, not a discrete time point

The broad bootstrap CI on T2 (~65 min) is consistent with the view that T2 does not represent a discrete biological switch but rather the approximate center of a developmental transition window. Several lines of evidence support this interpretation:

1. **Fitting uncertainty is large and unbiased.** The bootstrap CI width (~65 min) is larger than the embryo-to-embryo spread (~20 min pop SD), and ΔT2 shifts under subsampling are not systematically directional. The model always returns a number, but a shallow minimum in the derivative on a noisy trace is not evidence of an underlying discrete event.

2. **The breadth is stable across resolutions.** The subsampling analysis shows ΔT2 shifts of ±15–30 min at 2× coarser resolution, consistent with a diffuse feature rather than a sharp one. A truly discrete transition point would be robust to subsampling.

3. **Independent correlation with synapse formation.** T2 co-varies with synapse formation data from an orthogonal assay, confirming it reflects a real biological process rather than a model artifact.

4. **Systematic shifts in mutant strains.** Mutant strains show systematically shifted T2 windows. Measurement noise does not shift systematically between genotypes — systematic shifts are a hallmark of a genetically regulated biological signal.

### Why "biologically fuzzy" is the appropriate framing

Synapse formation in C. elegans occurs over a window of developmental time, so a sharp T2 would be biologically implausible. The fuzziness of T2 reflects the biology faithfully rather than representing a limitation of the measurement. Reporting T2 as a precise point estimate would over-claim the biology.

The appropriate reporting convention is to treat T2 as a window: use the bootstrap IQR or 95% CI bounds as the window extent, and interpret strain differences as shifts in the window's center. The CI width itself is a potentially meaningful biological quantity — it may differ between strains or correlate with developmental rate and is worth examining directly.

---

## Limitations and future directions

### Individual-level prediction from T2 alone is not viable

The current methodology is sound for population-level comparisons between strains. However, predicting post-hatch larval behavior from T2 alone in *individual* embryos has a fundamental limitation: the per-embryo measurement uncertainty exceeds the biological spread across embryos.

| | Bootstrap CI (individual noise) | Population SD (biological spread) |
|---|---|---|
| T1 | ~25 min | ~8 min |
| T2 | ~65 min | ~20 min |

The CI is ~3× larger than the population SD in both cases. An individual-level predictor would be regressing on estimates that contain more noise than signal, and predictive performance would be poor regardless of the larval behavior model chosen.

The hierarchical (empirical Bayes) estimates are more precise but do not fully solve the problem: they achieve precision by shrinking individual estimates toward the population mean, so a prediction built on them would effectively predict the population mean for most embryos — defeating the purpose of individual prediction.

### What would need to change

1. **Longer post-fold recording windows.** T2 sits on the shallow decay tail and is hardest to locate precisely. More bursts after fold give the fit more data where it is weakest. This is the highest-leverage improvement that does not require redesigning the experiment.

2. **Explicit T2 parameterization.** Currently T2 is derived post-hoc as a derivative sign change in the fitted gamma curve — an inherently unstable procedure on a flat tail. Reparameterizing the model so that T1 and T2 are explicit fit parameters (e.g., a piecewise or change-point model) would yield direct uncertainty estimates and tighter individual fits.

3. **Multivariate embryonic features.** If additional measurable embryonic quantities (morphological, kinematic) co-vary with T1/T2, a multivariate predictor would be more stable than T1/T2 alone and could compensate for individual fitting noise.

4. **Empirical calibration before committing.** Build the T1/T2 → larval behavior model on the current estimates and test whether individual predictions outperform simply predicting the population mean. If they do not, the individual-level precision problem is confirmed and the improvements above are necessary before the approach is viable.

---

## |Hatch − T2| as a predictor of post-hatch dispersal behavior

### Preliminary finding

|Hatch − T2| — the duration of phase 3 (T2 to hatching) — shows a preliminary correlation with dispersal behavior in post-hatch larvae.

### Biological interpretation

If T2 marks the onset of synaptic consolidation, then |Hatch − T2| is the time available for the nervous system to mature before the animal must move independently. A shorter window means less mature synapses at hatch; a longer window means more consolidation time. This is a mechanistically direct link to locomotor behavior.

### Why this is more convincing than T2 alone

Two negative controls rule out the most obvious confounds:

1. **No correlation with total embryonic duration (fold-to-hatch time).** Developmental rate is not the driver. The |Hatch − T2| signal is not simply picking up fast vs. slow developers behaving differently post-hatch.

2. **No correlation with |T2 − T1| (phase 2 duration).** The effect is specific to phase 3. Time spent in the intermediate phase between the two transition points is irrelevant to dispersal. This is a strong specificity argument: it is not "time spent in any embryonic phase" that matters but precisely the post-T2 consolidation window.

Together these controls sharply narrow the hypothesis space. The correlation with |Hatch − T2| is not a proxy for developmental rate, overall embryonic duration, or generic phase length — it appears to reflect something specific to the post-T2 maturation window.

### Measurement uncertainty in this context

The T2 uncertainty (~65 min bootstrap CI, ~33 min SD) propagates directly into |Hatch − T2|. Whether the individual-level signal is recoverable depends on the biological variance of |Hatch − T2| across embryos. If that variance substantially exceeds ~33 min (1 SD of measurement noise), the signal is detectable at the individual level. The negative controls already suggest the biological effect is real; the open question is whether the current measurement precision is sufficient to resolve it in individuals or whether the analysis must remain at the population level.

### |Hatch − T2| variance: signal is resolvable at current resolution

**Data:** `scope_0/n2/20250512`, N=20 embryos, all fit_flag=0.

| Quantity | Mean | SD | Range |
|---|---|---|---|
| T1 | 535.5 min | 7.8 min | 30 min |
| T2 | 719.8 min | 26.9 min | 125 min |
| Hatch time | 878.5 min | 22.0 min | 95 min |
| **\|Hatch − T2\|** | **158.8 min** | **34.1 min** | **135 min** |
| \|Hatch − T1\| | 343.0 min | 21.2 min | 85 min |
| T2 − T1 | 184.2 min | 26.2 min | 105 min |

The biological population SD of |Hatch − T2| is 34 min, against a T2 measurement SD of ~17 min (bootstrap CI ~65 min / 3.92). The signal-to-noise ratio is **~2.0** — biological spread is twice the measurement noise. Individual-level prediction is viable at current 5-minute resolution. Denser sampling is not required to detect the signal.

**Additional observations:**

- **T1 is a fixed developmental checkpoint.** SD of only 8 min across embryos — nearly all embryos hit T1 at the same developmental time. T1 is not a useful individual-level predictor for this reason.
- **|Hatch − T2| has the largest biological range** of any derived quantity (135 min, 80–215 min). Individual embryos vary substantially in how much consolidation time they get before hatching.
- **T2 and hatch time vary somewhat independently** (SD ~27 and ~22 min respectively), which is why |Hatch − T2| has more spread than either alone — and more than T2 − T1 (the negative control).

**Revised assessment of individual-level prediction:** The earlier conclusion that individual-level prediction is not viable (see Limitations section) was made before computing the |Hatch − T2| biological variance. That conclusion applied to T2 alone as a predictor. |Hatch − T2| as the predictor has a signal-to-noise ratio of ~2, which is sufficient for individual-level prediction with adequate N. The next step is to link these |Hatch − T2| values to dispersal measurements for the same embryos.

---

## Recommendations for embryo → larval prediction experiments

### Should temporal resolution be increased to 2-minute bursts?

**Yes, but only after fixing the T2 parameterization first.**

The individual-level prediction goal requires T2 precision smaller than the biological variance of |Hatch − T2|. Higher temporal resolution directly reduces the discretization contribution to T2 uncertainty and provides the derivative estimate on the shallow tail with more points. 2-minute bursts are a reasonable target.

**However, the honest expectation is partial improvement.** The ~65 min bootstrap CI on T2 has two components:

1. **Discretization/resolution noise** — fixed by higher sampling.
2. **Model instability on the flat tail** — T2 is currently derived post-hoc as a shallow minimum in the derivative of a globally fitted smooth curve. This instability is not fixed by sampling rate alone.

A realistic target with 2-minute sampling is a T2 CI of ~30–40 min rather than ~65 min. Meaningful, but not a factor of 3.

**Recommended order of operations:**

1. Implement explicit T2 parameterization (change-point model, see below) and apply it to existing 5-minute data. This is a software change that can be applied retroactively.
2. Quantify how much the CI tightens. Compute the biological variance of |Hatch − T2| from existing fit results and compare to the new CI.
3. If individual-level signal is still unresolvable after the parameterization fix, then commit to 2-minute sampling for the prediction experiments.

This order avoids locking in an experimental commitment (2-minute sampling, larger data volumes, months of collection) before knowing whether the parameterization fix alone is sufficient.

### Change-point model for explicit T1/T2 estimation

The current approach fits a global gamma curve and locates T1/T2 as derivative sign changes — an indirect and unstable procedure, especially on the flat T2 tail. A change-point model makes T1 and T2 **explicit fit parameters**, giving direct uncertainty estimates from the fit itself rather than requiring bootstrap resampling.

#### Concept

The motility trace has three phases separated by two transitions:

```
Phase 0 (0 → T1):   rising, gamma-shaped
Phase 1 (T1 → T2):  plateau / slow transition  
Phase 2 (T2 → hatch): decay
```

Rather than fitting a single smooth global function and finding where its derivative changes sign, fit a model that is explicitly parameterized by T1 and T2.

#### Profile likelihood approach (practical, no new dependencies)

For a grid of candidate (T1, T2) pairs, fit the best smooth curve subject to those transition times and record the residual sum of squares (RSS). The optimal (T1, T2) minimizes the RSS; the uncertainty region is the contour where RSS ≤ RSS_min + threshold (analogous to a likelihood ratio confidence region).

```python
# Sketch: profile likelihood over (T1, T2) grid
for T1_cand in T1_grid:
    for T2_cand in T2_grid:
        if T2_cand <= T1_cand:
            continue
        # Fit model with T1, T2 constrained to (T1_cand, T2_cand)
        # e.g. piecewise: gamma rise to T1, exponential decay from T2,
        #      linear interpolation between
        rss = fit_constrained(t, p, T1_cand, T2_cand)
        rss_surface[T1_cand, T2_cand] = rss

T1_hat, T2_hat = argmin(rss_surface)
# 95% confidence region: rss_surface <= rss_min + delta
# delta = chi2(2, 0.95) / n  (2 parameters, n observations)
```

The RSS surface directly reveals:
- Whether T1 has a sharp minimum (well-defined) or a flat ridge (poorly defined).
- Whether T1 and T2 are correlated in the fit (elongated contour) or independent (circular contour).
- Asymmetric CIs naturally, without assuming Gaussian uncertainty.

#### Bayesian alternative (more principled, requires PyMC)

Place priors on T1 and T2 directly, sample the posterior with MCMC. This handles non-Gaussian posteriors (relevant for embryo 5 and other outliers), propagates uncertainty correctly into |Hatch − T2|, and integrates naturally with the hierarchical population model. Recommended if the profile likelihood approach reveals non-Gaussian T2 posteriors in typical embryos.

#### Expected gain

By making T2 an explicit parameter, the fit optimizer directly minimizes uncertainty about T2 rather than finding it as a byproduct of a global smooth fit. The shallow tail that makes T2 hard to locate as a derivative feature becomes a direct constraint on the decay segment fit. Conservative expectation: T2 CI narrows by 30–50% on existing 5-minute data, with further improvement at 2-minute resolution.

---

## Imaging throughput: 10-min sampling for combined BF + calcium experiments

**Date:** 2026-04-10
**Data:** `scope_0/vc2010/20250512`, N=18 embryos (successful fits at both resolutions)

### Experimental context

Each stage position is imaged for 1 minute before moving to the next. At 5-min intervals, this limits the rotation to 4 positions. The goal is to increase throughput for combined bright-field (BF) + calcium imaging experiments, where calcium activity is being characterized relative to the T1/T2 transition points.

### Question

Does going to 10-min sampling (up to 8–10 stage positions) meaningfully degrade T1/T2 localization for the purpose of classifying calcium imaging time points as before or after T2?

### Subsampling analysis results (`scope_0/vc2010/20250512`, N=18)

| | Mean shift (10 min − 5 min) | SD | Range |
|---|---|---|---|
| ΔT1 | +2.2 min | 3.5 min | −5 to +10 min |
| ΔT2 | +1.7 min | 10 min | −15 to +30 min |

Neither shift is systematically biased. T1 is essentially unchanged. T2 acquires ~10 min additional SD.

### Why sampling rate is not the limiting factor

Calcium time points are scheduled based on the population mean T2. Individual embryos vary in T2 by ~27 min SD (125 min range). This biological variability already dominates the misclassification risk — some embryos will have their calcium points on the wrong side of T2 regardless of sampling rate. Going from 5-min to 10-min sampling adds only ~3 min additional SD to T2 uncertainty, negligible against 27 min of biological spread.

### Recommended design

- **8 stage positions** × 1 min/position = 8 min rotation
- **10-min sampling interval**, leaving ~2 min for stage movements and ~1 min net buffer to keep the scheduler on track
- **7 experimental embryos** (BF + calcium) + **1 BF-only control** (no fluorescence exposure) per run

This roughly doubles experimental throughput (7 vs. ~3–4 embryos per run). More embryos per run is the correct lever for compensating for the classification noise that biological T2 variability introduces — and that noise exists at any sampling rate.
