# Updates and Fixes Relative to Old Codebase

This document records deliberate changes from the original `embryomotility` pipeline,
including bug fixes, behavioral corrections, and analysis improvements.

---

## 1. Gamma motility fit: fitting window upper bound

**Location:** `scripts/run_embryo_motility_fit.py`, `configs/config.ini`

**Old behavior:** The upper bound of the gamma fit window was hardcoded to 800 minutes
inside `embryo_fit.py`:
```python
tmax = np.min(np.where(tmean >= min(hatch_time, 800))[0])
```

**New behavior:** The fit window upper bound is set by `fit_time_range` in
`configs/config.ini` (currently `400,800`), separate from the plot display range
`plot_time_range` (`400,900`).

**Why it matters:** The old config had a `trange` parameter used only for plotting
(`400,900`), while the actual fitting silently used 800. In the new code these are
explicitly separated: `trange` controls the fit window, `plot_trange` controls the
plot x-axis. Using 900 as the fit ceiling (as the old config implied) would include
post-hatch data and produce different gamma parameters from the original pipeline.

---

## 2. Gamma motility fit: fold burst inclusion (`tmin` boundary condition)

**Location:** `scripts/run_embryo_motility_fit.py`

**Old behavior:** The old code computed `tmean` using an artificial `tbins` array that
placed burst midpoints at fractional minute values. Whether the fold burst itself was
included in the fitting window depended on where within the burst the fold event was
annotated:

```python
# tmean[fold_burst] = (9.5 - fdx_frame) * 0.05 + 435
# included if fold_frame < 9.5 (first half of burst), excluded otherwise
tmin = np.min(np.where(tmean > fparams['fold_time'])[0])
```

This meant roughly half of all embryos had their fit anchored one burst earlier than
the other half, purely as an artifact of annotation timing within a burst — not biology.

**New behavior:** `tmin` uses `>=` so the fold burst is always included:
```python
tmin_candidates = np.where(tmean >= fparams['fold_time'])[0]
```

**Why it matters:** The gamma model's rising phase (`A * t^alpha * exp(-beta*t)`) is
anchored by the earliest data points in the fit window. The fold burst is the first
burst containing post-fold motility data and should always be the start of the fit.
Excluding it in ~50% of embryos introduced random variance into the estimated
parameters (A, alpha, beta, B, gamma) and critical time points (T1, T2) that had no
biological meaning. Because the gamma model fits in normalized time `[0, 1]`, a
one-burst shift in `tmin` changes the normalization scale, systematically shifting
all five parameters and both critical points even when the underlying motility
trajectory is identical.

The `>=` boundary is the correct and consistent behavior: fit the interval
[fold, hatch], inclusive of the fold burst.
