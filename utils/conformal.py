from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing import Tuple, Dict, List, Optional

def compute_coverage(
    y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike
) -> float:
    return float(np.mean((np.asarray(y_true) >= np.asarray(lower)) & (np.asarray(y_true) <= np.asarray(upper))))

def compute_interval_width(
    lower: ArrayLike, upper: ArrayLike
) -> Tuple[float, float]:
    widths = np.asarray(upper) - np.asarray(lower)
    return float(np.mean(widths)), float(np.median(widths))

def compute_interval_score(
    y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float
) -> float:
    """Gneiting & Raftery interval score (lower is better)."""
    width = upper - lower
    penalty_low = (2.0 / alpha) * (lower - y_true) * (y_true < lower)
    penalty_high = (2.0 / alpha) * (y_true - upper) * (y_true > upper)
    return np.mean(width + penalty_low + penalty_high)

# Neutral band used throughout the manuscript: Neutral is |y| <= thr
# (labels lie in [-3, 3] for MOSI/MOSEI and in [-1, 1] for CH-SIMS v2).
NEUTRAL_THR: Dict[str, float] = {"mosi": 1.0, "mosei": 1.0, "sims": 0.3}


def conditional_coverage_by_sentiment(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    neutral_thr: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    """Conditional coverage by negative / neutral (|y| <= neutral_thr) / positive.

    Pass ``neutral_thr=NEUTRAL_THR[dataset]`` to match the manuscript. The
    default of 0.0 keeps the historical behaviour of treating only exact zeros
    as Neutral, which is almost empty on continuous labels.
    """
    yt = np.asarray(y_true).flatten()
    yp = np.asarray(y_pred).flatten()
    lo = np.asarray(lower).flatten()
    up = np.asarray(upper).flatten()

    neutral = np.abs(yt) <= neutral_thr
    negative = yt < -neutral_thr
    positive = yt > neutral_thr

    results = {}
    for label, mask in [("Negative", negative), ("Neutral", neutral), ("Positive", positive)]:
        if mask.sum() == 0:
            results[label] = {
                "count": 0,
                "coverage": np.nan,
                "avg_width": np.nan,
                "med_width": np.nan,
                "q1_width": np.nan,
                "q3_width": np.nan,
            }
            continue
        widths = up[mask] - lo[mask]
        results[label] = {
            "count": int(mask.sum()),
            "coverage": round(compute_coverage(yt[mask], lo[mask], up[mask]), 4),
            "avg_width": round(np.mean(widths), 4),
            "med_width": round(np.median(widths), 4),
            "q1_width": round(np.percentile(widths, 25), 4),
            "q3_width": round(np.percentile(widths, 75), 4),
        }
    return results

def conditional_coverage_by_bucket(
    y_pred: ArrayLike, y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike,
    label_range: float = 3.0, bucket_by: str = "true",
) -> Dict[str, Dict[str, float]]:
    """Conditional coverage by true-label or prediction buckets.

    MOSI/MOSEI (label_range=3.0): [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3]
    SIMS    (label_range=1.0): [-1,-0.5) [-0.5,0) [0,0.5) [0.5,1]
    """
    yt = np.asarray(y_true).flatten()
    yp = np.asarray(y_pred).flatten()
    lo = np.asarray(lower).flatten()
    up = np.asarray(upper).flatten()

    bucket_values = yt if bucket_by == "true" else yp
    if bucket_by not in {"true", "pred"}:
        raise ValueError("bucket_by must be 'true' or 'pred'")

    if label_range <= 1.5:
        bucket_edges = [-1.0, -0.5, 0.0, 0.5, 1.0]
    else:
        bucket_edges = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    results = {}
    for i in range(len(bucket_edges) - 1):
        low, high = bucket_edges[i], bucket_edges[i + 1]
        is_last = (i == len(bucket_edges) - 2)
        if is_last:
            mask = (bucket_values >= low) & (bucket_values <= high)
        else:
            mask = (bucket_values >= low) & (bucket_values < high)
        label = f"[{low},{high}]" if is_last else f"[{low},{high})"
        if mask.sum() == 0:
            results[label] = {
                "count": 0,
                "coverage": np.nan,
                "avg_width": np.nan,
                "med_width": np.nan,
                "q1_width": np.nan,
                "q3_width": np.nan,
            }
            continue
        widths = up[mask] - lo[mask]
        results[label] = {
            "count": int(mask.sum()),
            "coverage": round(compute_coverage(yt[mask], lo[mask], up[mask]), 4),
            "avg_width": round(np.mean(widths), 4),
            "med_width": round(np.median(widths), 4),
            "q1_width": round(np.percentile(widths, 25), 4),
            "q3_width": round(np.percentile(widths, 75), 4),
        }
    return results

class SplitConformalPredictor:
    """Level 1: Split conformal prediction with constant-width intervals."""

    def __init__(self) -> None:
        self._q: Optional[float] = None
        self._residuals: Optional[NDArray[np.float64]] = None

    def calibrate(self, y_true: ArrayLike, y_pred: ArrayLike) -> None:
        residuals = np.abs(np.asarray(y_true).flatten() - np.asarray(y_pred).flatten())
        self._residuals = residuals

    def predict(
        self, y_pred: ArrayLike, alpha: float
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._residuals is None:
            raise RuntimeError("Must call calibrate() first")
        yp = np.asarray(y_pred).flatten()
        n = len(self._residuals)
        q_idx = int(np.ceil((1 - alpha) * (n + 1))) - 1
        q_idx = min(q_idx, n - 1)
        q = np.sort(self._residuals)[q_idx]
        self._q = q
        lower = yp - q
        upper = yp + q
        return lower, upper

class MCAdaptiveConformalPredictor:
    """Level 1.5: Locally adaptive conformal prediction using MC dropout variance."""

    def __init__(self) -> None:
        self._q: Optional[float] = None
        self._scores: Optional[NDArray[np.float64]] = None

    def calibrate(
        self, y_true: ArrayLike, y_pred: ArrayLike, mc_std: ArrayLike
    ) -> None:
        yt = np.asarray(y_true).flatten()
        yp = np.asarray(y_pred).flatten()
        std = np.asarray(mc_std).flatten()
        std = np.maximum(std, 1e-8)
        self._scores = np.abs(yt - yp) / std

    def predict(
        self, y_pred: ArrayLike, mc_std: ArrayLike, alpha: float
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._scores is None:
            raise RuntimeError("Must call calibrate() first")
        yp = np.asarray(y_pred).flatten()
        std = np.asarray(mc_std).flatten()
        std = np.maximum(std, 1e-8)

        n = len(self._scores)
        q_idx = int(np.ceil((1 - alpha) * (n + 1))) - 1
        q_idx = min(q_idx, n - 1)
        q = np.sort(self._scores)[q_idx]
        self._q = q

        half_width = q * std
        lower = yp - half_width
        upper = yp + half_width
        return lower, upper

def _conformal_q_from_scores(scores: ArrayLike, alpha: float) -> float:
    scores = np.asarray(scores, dtype=np.float64).flatten()
    if len(scores) == 0:
        raise ValueError("scores must not be empty")
    q_idx = int(np.ceil((1 - alpha) * (len(scores) + 1))) - 1
    q_idx = max(0, min(q_idx, len(scores) - 1))
    return float(np.sort(scores)[q_idx])

def weighted_quantile_index(values: ArrayLike, weights: ArrayLike, q_idx: int) -> float:
    """Weighted index quantile without interpolation."""
    vals = np.asarray(values, dtype=np.float64).flatten()
    w = np.asarray(weights, dtype=np.float64).flatten()
    if len(vals) != len(w):
        raise ValueError("values and weights must have the same length")
    order = np.argsort(vals)
    sorted_w = w[order]
    cdf = np.cumsum(sorted_w)
    total = cdf[-1]
    if total <= 0:
        finite = vals[np.isfinite(vals)]
        return float(finite.max()) if len(finite) else float("inf")
    target = (q_idx + 1) / len(vals)
    idx = np.searchsorted(cdf / total, target, side="left")
    return float(vals[order][min(idx, len(vals) - 1)])

class LocalizedConformalPredictor:
    """Kernel-local conformal intervals using test-time [prediction, MC std]."""

    def __init__(self, kernel_bandwidth: Optional[float] = None, n_candidates: int = 30) -> None:
        self._bandwidth = kernel_bandwidth
        self._n_candidates = n_candidates
        self._cal_X_std: Optional[NDArray[np.float64]] = None
        self._cal_mean: Optional[NDArray[np.float64]] = None
        self._cal_std: Optional[NDArray[np.float64]] = None
        self._cal_scores: Optional[NDArray[np.float64]] = None
        self._cal_true: Optional[NDArray[np.float64]] = None
        self._cal_pred: Optional[NDArray[np.float64]] = None

    def calibrate(
        self,
        cal_true: ArrayLike,
        cal_pred: ArrayLike,
        cal_mc_std: ArrayLike,
        cal_scores: ArrayLike,
        alpha: float = 0.1,
    ) -> None:
        self._cal_true = np.asarray(cal_true, dtype=np.float64).flatten()
        self._cal_pred = np.asarray(cal_pred, dtype=np.float64).flatten()
        cal_std = np.asarray(cal_mc_std, dtype=np.float64).flatten()
        raw_X = np.column_stack([self._cal_pred, cal_std])
        self._cal_mean = raw_X.mean(axis=0)
        self._cal_std = raw_X.std(axis=0) + 1e-8
        self._cal_X_std = (raw_X - self._cal_mean) / self._cal_std
        self._cal_scores = np.asarray(cal_scores, dtype=np.float64).flatten()
        if self._bandwidth is None:
            self._bandwidth = self._select_bandwidth(alpha, n_candidates=self._n_candidates)

    def _standardize(self, pred: ArrayLike, mc_std: ArrayLike) -> NDArray[np.float64]:
        if self._cal_mean is None or self._cal_std is None:
            raise RuntimeError("Must call calibrate() first")
        raw_X = np.column_stack([
            np.asarray(pred, dtype=np.float64).flatten(),
            np.asarray(mc_std, dtype=np.float64).flatten(),
        ])
        return (raw_X - self._cal_mean) / self._cal_std

    def _select_bandwidth(self, alpha: float, n_candidates: int = 30) -> float:
        assert self._cal_X_std is not None
        assert self._cal_scores is not None
        assert self._cal_true is not None
        assert self._cal_pred is not None
        n = len(self._cal_scores)
        idx = np.random.RandomState(42).permutation(n)
        split = max(1, int(n * 0.7))
        if split >= n:
            return 1.0
        sub_idx, val_idx = idx[:split], idx[split:]
        sub_X = self._cal_X_std[sub_idx]
        sub_s = self._cal_scores[sub_idx]
        val_X = self._cal_X_std[val_idx]
        val_true = self._cal_true[val_idx]
        val_pred = self._cal_pred[val_idx]

        dists = np.linalg.norm(sub_X[:, None] - sub_X[None, :], axis=2)
        median_dist = np.median(dists[dists > 0]) if (dists > 0).any() else 1.0
        candidates = np.logspace(-1, 1, n_candidates) * median_dist

        best_bandwidth, best_width = None, np.inf
        for sigma in candidates:
            self._bandwidth = float(sigma)
            lo, up = self._predict_impl(val_X, val_pred, sub_X, sub_s, alpha)
            cov = compute_coverage(val_true, lo, up)
            avg_w, _ = compute_interval_width(lo, up)
            if cov >= 1 - alpha and avg_w < best_width:
                best_bandwidth, best_width = float(sigma), avg_w
        return best_bandwidth if best_bandwidth is not None else float(median_dist)

    def predict(
        self, test_pred: ArrayLike, test_mc_std: ArrayLike, alpha: float
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._cal_X_std is None or self._cal_scores is None:
            raise RuntimeError("Must call calibrate() first")
        center = np.asarray(test_pred, dtype=np.float64).flatten()
        X_std = self._standardize(center, test_mc_std)
        return self._predict_impl(X_std, center, self._cal_X_std, self._cal_scores, alpha)

    def _predict_impl(
        self,
        X_std: NDArray[np.float64],
        center_pred: ArrayLike,
        ref_X_std: NDArray[np.float64],
        ref_scores: ArrayLike,
        alpha: float,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._bandwidth is None:
            raise RuntimeError("Must call calibrate() first")
        centers = np.asarray(center_pred, dtype=np.float64).flatten()
        ref_scores_arr = np.asarray(ref_scores, dtype=np.float64).flatten()
        q_idx = int(np.ceil((1 - alpha) * (len(ref_scores_arr) + 1))) - 1
        q_idx = max(0, min(q_idx, len(ref_scores_arr) - 1))
        lo, up = np.empty(len(X_std)), np.empty(len(X_std))
        finite_max = float(np.max(ref_scores_arr))
        self.n_fallback = 0
        for i, x in enumerate(X_std):
            weights = np.append(self._kernel_weights_raw(x, ref_X_std), 1.0)
            q = weighted_quantile_index(np.append(ref_scores_arr, np.inf), weights, q_idx)
            if np.isinf(q):
                q = finite_max
                self.n_fallback += 1
            lo[i] = centers[i] - q
            up[i] = centers[i] + q
        return lo, up

    def _kernel_weights_raw(
        self, x_test_std: NDArray[np.float64], ref_X_std: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        diff = ref_X_std - x_test_std
        dist_sq = np.sum(diff ** 2, axis=1)
        bandwidth = max(float(self._bandwidth), 1e-8)
        return np.exp(-dist_sq / (2 * bandwidth ** 2))

class DensityScorePredictor:
    """Conformal intervals from Gaussian MVE density scores."""

    def __init__(self, sigma_clip: float = 1e-4) -> None:
        self._cal_scores: Optional[NDArray[np.float64]] = None
        self._sigma_clip = sigma_clip

    def calibrate(
        self, cal_true: ArrayLike, cal_mean: ArrayLike, cal_logvar: ArrayLike
    ) -> None:
        self._cal_scores = self._density_score(cal_true, cal_mean, cal_logvar)

    def predict(
        self, test_mean: ArrayLike, test_logvar: ArrayLike, alpha: float
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._cal_scores is None:
            raise RuntimeError("Must call calibrate() first")
        q = _conformal_q_from_scores(self._cal_scores, alpha)
        mean = np.asarray(test_mean, dtype=np.float64).flatten()
        logvar = np.asarray(test_logvar, dtype=np.float64).flatten()
        sigma = np.sqrt(np.exp(logvar) + self._sigma_clip)
        rhs = 2 * q - 2 * np.log(sigma)
        half_width = np.sqrt(np.maximum(rhs, 0.0)) * sigma
        return mean - half_width, mean + half_width

    def _density_score(
        self, y_true: ArrayLike, mean: ArrayLike, logvar: ArrayLike
    ) -> NDArray[np.float64]:
        yt = np.asarray(y_true, dtype=np.float64).flatten()
        mu = np.asarray(mean, dtype=np.float64).flatten()
        lv = np.asarray(logvar, dtype=np.float64).flatten()
        var = np.exp(lv) + self._sigma_clip
        return 0.5 * (np.log(var) + (yt - mu) ** 2 / var)

def compute_dce(
    y_true: ArrayLike, mean_pred: ArrayLike, logvar_pred: ArrayLike, n_bins: int = 20
) -> Dict[str, object]:
    """Distributional calibration error for Gaussian predictive distributions."""
    from scipy.stats import norm

    yt = np.asarray(y_true, dtype=np.float64).flatten()
    mu = np.asarray(mean_pred, dtype=np.float64).flatten()
    lv = np.asarray(logvar_pred, dtype=np.float64).flatten()
    sigma = np.sqrt(np.exp(lv) + 1e-6)
    pit = norm.cdf(yt, loc=mu, scale=sigma)
    pit_sorted = np.sort(pit)
    n = len(pit_sorted)
    ecdf = np.arange(1, n + 1) / n
    dce_ks = float(np.max(np.abs(ecdf - pit_sorted)))

    bin_edges = np.linspace(0, 1, n_bins + 1)
    dce_binned = 0.0
    for j in range(n_bins):
        if j == n_bins - 1:
            mask = (pit >= bin_edges[j]) & (pit <= bin_edges[j + 1])
        else:
            mask = (pit >= bin_edges[j]) & (pit < bin_edges[j + 1])
        dce_binned += abs(mask.sum() / n - 1.0 / n_bins)
    return {"dce_ks": dce_ks, "dce_binned": float(dce_binned), "pit_values": pit}

class MondrianConformalPredictor:
    """Mondrian conformal prediction: per-group quantiles for conditional coverage.

    Guarantees coverage ≥ 1-α within each group (e.g. sentiment polarity),
    not just marginally over all samples.
    """

    def __init__(self) -> None:
        self._qs: Dict[str, NDArray[np.float64]] = {}
        self._groups: Optional[NDArray[np.object_]] = None

    def calibrate(
        self, y_true: ArrayLike, y_pred: ArrayLike, groups: ArrayLike
    ) -> None:
        yt = np.asarray(y_true).flatten()
        yp = np.asarray(y_pred).flatten()
        self._groups = np.asarray(groups).flatten()
        residuals = np.abs(yt - yp)
        for g in np.unique(self._groups):
            mask = self._groups == g
            if mask.sum() == 0:
                continue
            self._qs[g] = np.sort(residuals[mask])

    def predict(
        self, y_pred: ArrayLike, groups: ArrayLike, alpha: float
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        if not self._qs:
            raise RuntimeError("Must call calibrate() first")
        yp = np.asarray(y_pred).flatten()
        grps = np.asarray(groups).flatten()
        lower = np.zeros_like(yp)
        upper = np.zeros_like(yp)
        for g in np.unique(grps):
            mask = grps == g
            if g not in self._qs:
                continue
            scores = self._qs[g]
            n = len(scores)
            q_idx = int(np.ceil((1 - alpha) * (n + 1))) - 1
            q_idx = min(q_idx, n - 1)
            q = scores[q_idx]
            lower[mask] = yp[mask] - q
            upper[mask] = yp[mask] + q
        return lower, upper

def sentiment_group(y: ArrayLike, neutral_thr: float = 0.0) -> NDArray[np.object_]:
    """Map continuous sentiment to polarity group: negative, neutral, positive.

    Neutral is ``|y| <= neutral_thr``. The manuscript uses
    ``NEUTRAL_THR[dataset]`` (1.0 on MOSI and MOSEI, 0.3 on CH-SIMS v2), so any
    caller reproducing the paper's group-conditional numbers must pass it. The
    default of 0.0 splits on sign and is kept only for backward compatibility.
    """
    y = np.asarray(y).flatten()
    groups = np.full_like(y, "neutral", dtype=object)
    groups[y < -neutral_thr] = "negative"
    groups[y > neutral_thr] = "positive"
    return groups

def mc_dropout_interval(
    y_pred: ArrayLike, mc_std: ArrayLike, alpha: float
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Baseline: raw MC Dropout intervals (Gaussian assumption, no conformal)."""
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / 2)
    yp = np.asarray(y_pred).flatten()
    std = np.asarray(mc_std).flatten()
    std = np.maximum(std, 1e-8)
    lower = yp - z * std
    upper = yp + z * std
    return lower, upper

def residual_bootstrap_interval(
    cal_true: ArrayLike,
    cal_pred: ArrayLike,
    y_pred: ArrayLike,
    alpha: float,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Classical resample-based prediction interval (NOT conformal, no finite-sample guarantee).

    Uses calibration residuals to estimate symmetric quantiles:
        lower = ŷ + quantile(α/2) of calibration residuals
        upper = ŷ + quantile(1−α/2) of calibration residuals

    This is a bootstrap-style baseline: no (n+1) correction, no exchangeability
    guarantee. Included to answer "would a simple residual bootstrap suffice?"
    """
    yt = np.asarray(cal_true).flatten()
    yp = np.asarray(cal_pred).flatten()
    residuals = yt - yp
    q_low = np.quantile(residuals, alpha / 2)
    q_high = np.quantile(residuals, 1 - alpha / 2)
    y_pred_arr = np.asarray(y_pred).flatten()
    return y_pred_arr + q_low, y_pred_arr + q_high

SIMS_CLASS_CENTERS = [-0.9, -0.4, 0.0, 0.4, 0.9]

_SIMS_LABEL_TO_CLASS = {}
for _label in [-1.0, -0.8]:
    _SIMS_LABEL_TO_CLASS[_label] = -0.9
for _label in [-0.6, -0.4, -0.2]:
    _SIMS_LABEL_TO_CLASS[_label] = -0.4
for _label in [-0.1, 0.0]:
    _SIMS_LABEL_TO_CLASS[_label] = 0.0
for _label in [0.2, 0.4, 0.6]:
    _SIMS_LABEL_TO_CLASS[_label] = 0.4
for _label in [0.8, 1.0]:
    _SIMS_LABEL_TO_CLASS[_label] = 0.9

def map_to_5class_sims(y: ArrayLike) -> NDArray[np.float64]:
    """Map continuous sentiment value to SIMS 5-class center.

    StrongNeg={-1.0,-0.8}→-0.9, WeakNeg={-0.6,-0.4,-0.2}→-0.4,
    Neutral={0}→0, WeakPos={0.2,0.4,0.6}→0.4, StrongPos={0.8,1.0}→0.9
    """
    y_arr = np.asarray(y).flatten()
    mapped = np.zeros_like(y_arr, dtype=np.float64)
    for raw_label, center in _SIMS_LABEL_TO_CLASS.items():
        mapped[np.isclose(y_arr, raw_label)] = center
    return mapped

CLASS_CENTERS = [-3, -2, -1, 0, 1, 2, 3]

def map_to_7class(y: ArrayLike) -> NDArray[np.int_]:
    """Map continuous sentiment [-3, 3] to 7-class index {-3, -2, ..., 3}."""
    y = np.asarray(y).flatten()
    return np.clip(np.round(y).astype(int), -3, 3)

class ClassificationConformalPredictor:
    """Conformal prediction sets for 7-class sentiment classification.

    Uses the same nonconformity score as regression (|ŷ − y|), but outputs
    discrete prediction sets instead of continuous intervals.
    """

    def __init__(self, class_centers: Optional[List[int]] = None, class_mapper=None) -> None:
        self.class_centers: List[int] = class_centers or CLASS_CENTERS
        self.class_mapper = class_mapper
        self._residuals: Optional[NDArray[np.float64]] = None
        self._q: Optional[float] = None

    def calibrate(self, y_true: ArrayLike, y_pred: ArrayLike) -> None:
        yt = np.asarray(y_true).flatten()
        if self.class_mapper is not None:
            yt = self.class_mapper(yt)
        residuals = np.abs(yt - np.asarray(y_pred).flatten())
        self._residuals = residuals

    def predict(
        self, y_pred: ArrayLike, alpha: float
    ) -> List[List[int]]:
        if self._residuals is None:
            raise RuntimeError("Must call calibrate() first")
        yp = np.asarray(y_pred).flatten()
        n = len(self._residuals)
        q_idx = int(np.ceil((1 - alpha) * (n + 1))) - 1
        q_idx = min(q_idx, n - 1)
        q = np.sort(self._residuals)[q_idx]
        self._q = q
        sets = []
        for pred in yp:
            included = sorted([c for c in self.class_centers if abs(pred - c) <= q])
            if not included:
                included = [min(self.class_centers, key=lambda c: abs(pred - c))]
            sets.append(included)
        return sets

def classification_set_metrics(
    y_true_cont: ArrayLike, prediction_sets: List[List[int]], class_mapper=map_to_7class
) -> Dict[str, object]:
    """Compute coverage, set size distribution, and singleton rate."""
    yt = class_mapper(np.asarray(y_true_cont).flatten())
    n = len(yt)
    covered = sum(true_c in pset for true_c, pset in zip(yt, prediction_sets))
    sizes = [len(s) for s in prediction_sets]
    singletons = sizes.count(1)
    size_dist = {s: sizes.count(s) for s in sorted(set(sizes))}
    return {
        'coverage': round(covered / n, 4),
        'avg_set_size': round(np.mean(sizes), 3),
        'med_set_size': int(np.median(sizes)),
        'singleton_rate': round(singletons / n, 4),
        'max_set_size': max(sizes),
        'size_distribution': size_dist,
    }

def classification_conditional_by_sentiment(
    y_true_cont: ArrayLike, prediction_sets: List[List[int]], class_mapper=map_to_7class
) -> Dict[str, Dict[str, float]]:
    """Conditional set metrics by true sentiment polarity."""
    yt = np.asarray(y_true_cont).flatten()
    negative = yt < 0
    neutral = yt == 0
    positive = yt > 0
    results = {}
    for label, mask in [("Negative", negative), ("Neutral", neutral), ("Positive", positive)]:
        if mask.sum() == 0:
            results[label] = {"count": 0, "coverage": 0.0, "avg_size": 0.0}
            continue
        subset = [prediction_sets[i] for i in range(len(yt)) if mask[i]]
        yt_sub = class_mapper(yt[mask])
        cov = sum(t in p for t, p in zip(yt_sub, subset)) / len(subset)
        avg_sz = np.mean([len(s) for s in subset])
        results[label] = {
            "count": int(mask.sum()),
            "coverage": round(cov, 4),
            "avg_size": round(avg_sz, 3),
        }
    return results
