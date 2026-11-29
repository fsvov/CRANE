"""CRANE visualization module — publication-quality figures.

All figures are saved to figures/ as PNG files (300 DPI).
Uses matplotlib + seaborn. Non-interactive Agg backend for HPC compatibility.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

FIGSIZE = (7, 5)
FIGSIZE_WIDE = (10, 5)
COLORS = {
    'split': '#3498db', 'adaptive': '#e74c3c', 'mondrian': '#9b59b6',
    'localized': '#34495e', 'mve': '#2ecc71', 'mve_density': '#16a085',
    'raw': '#e95a2b', 'bootstrap': '#8e44ad', 'mve_raw': '#1abc9c', 'ensemble': '#e67e22',
    'text': '#1abc9c', 'audio': '#f39c12', 'multi': '#e74c3c',
    'neg': '#e74c3c', 'neutral': '#f39c12', 'pos': '#2ecc71',
    'covered': '#2ecc71', 'missed': '#e74c3c',
}
SET_SIZE_COLORS = {1: '#3498db', 2: '#2ecc71', 3: '#f39c12', 4: '#e74c3c',
                   5: '#9b59b6', 6: '#e67e22', 7: '#95a5a6'}
SENTIMENT_NAMES = ['Negative', 'Neutral', 'Positive']

_fig_dir = 'figures'
_dataset_label = ''
_file_tag = ''

def set_figures_dir(path, dataset_label='', file_tag=''):
    global _fig_dir, _dataset_label, _file_tag
    _fig_dir = path
    _dataset_label = dataset_label
    _file_tag = file_tag
    os.makedirs(_fig_dir, exist_ok=True)

def _ensure_dir():
    os.makedirs(_fig_dir, exist_ok=True)

def _save(name, tight=True):
    if _file_tag:
        stem, ext = os.path.splitext(name)
        name = f"{stem}__{_file_tag}{ext}"
    path = os.path.join(_fig_dir, name)
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

def coverage_width_tradeoff(data):
    """Pareto-style plot: coverage vs med_width for all methods across α levels.

    data keys:
      methods: list of method names
      alphas: list of α values
      results: dict[method_name] → {α: (coverage, med_width)}
    """
    _ensure_dir()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    markers = {'Split': 's', 'Adaptive': 'o', 'Mondrian': 'D',
               'Localized': 'v', 'MVE': '^', 'MVE Density': 'h',
               'MC RAW': 'x'}
    method_colors = {'Split': COLORS['split'], 'Adaptive': COLORS['adaptive'],
                     'Mondrian': COLORS['mondrian'], 'Localized': COLORS['localized'],
                     'MVE': COLORS['mve'], 'MVE Density': COLORS['mve_density'],
                     'MC RAW': COLORS['raw']}

    for method in data['methods']:
        if method not in data['results']:
            continue
        pts = data['results'][method]
        alphas_sorted = sorted(pts.keys())
        covs = [pts[a][0] for a in alphas_sorted]
        widths = [pts[a][1] for a in alphas_sorted]
        mk = markers.get(method, 'o')
        clr = method_colors.get(method, '#333')
        ms = 10 if method == 'MC RAW' else 8
        lw = 2.0 if method == 'MC RAW' else 1.5
        ax.plot(widths, covs, marker=mk, color=clr, label=method, markersize=ms,
                linewidth=lw, markeredgewidth=0.5, markeredgecolor='white')

        if method == 'MC RAW':
            raw_cov_label = f'{covs[1]:.0%}' if len(covs) > 1 else '?'
            ax.annotate(f'MC Dropout RAW\n(coverage ≈ {raw_cov_label}, no calibration)',
                        xy=(widths[1], covs[1]), xytext=(widths[1] + 1.5, covs[1] + 0.15),
                        fontsize=8, color=clr, fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color=clr, lw=1.2))

    for a in sorted(data['alphas']):
        ax.axhline(y=1 - a, color='gray', linestyle='--', alpha=0.2, linewidth=0.8)

    ax.set_xlabel('Median Interval Width (↓ better)', fontsize=11)
    ax.set_ylabel('Coverage (→ target)', fontsize=11)
    ax.set_title(f'{_dataset_label} — Coverage–Width Trade-off Across Methods and α Levels', fontsize=12)
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
    ax.set_xlim(left=0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    _save('coverage_width_tradeoff.png')

def calibration_sensitivity(data):
    """Dual-axis plot: coverage and median width vs n_cal.

    data keys:
      n_cal: list of calibration sizes
      split_cov, adapt_cov: coverage for each size
      split_w, adapt_mw: width for each size
    """
    _ensure_dir()
    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    ax2 = ax1.twinx()

    nc = data['n_cal']
    ax1.plot(nc, data['split_cov'], 's-', color=COLORS['split'], label='Split Coverage', markersize=6)
    ax1.plot(nc, data['adapt_cov'], 'o-', color=COLORS['adaptive'], label='Adaptive Coverage', markersize=6)
    ax1.axhline(y=0.90, color='gray', linestyle='--', alpha=0.4, linewidth=1)
    ax1.text(0.02, 0.90, 'target 90%', transform=ax1.get_yaxis_transform(),
             fontsize=8, color='gray', va='bottom')

    ax2.plot(nc, data['split_w'], 's:', color=COLORS['split'], label='Split Width', markersize=5, alpha=0.6, linewidth=2)
    ax2.plot(nc, data['adapt_mw'], 'o-.', color=COLORS['adaptive'], label='Adaptive Med Width', markersize=5, alpha=0.6, linewidth=2)

    ax1.set_xlabel('Calibration Set Size (n_cal)', fontsize=11)
    ax1.set_ylabel('Coverage', fontsize=11, color='#333')
    ax2.set_ylabel('Median Width', fontsize=11, color='#666')
    ax1.set_title(f'{_dataset_label} — Calibration Size Sensitivity (α=0.10)', fontsize=12)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(lines1 + lines2, labels1 + labels2, loc='lower center',
               bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=7, framealpha=0.9)

    ax1.set_ylim(0.80, 1.0)
    ax1.grid(True, alpha=0.3)
    fig.subplots_adjust(bottom=0.22)
    _save('calibration_sensitivity.png', tight=False)

def ubg_confidence(conf_text, conf_audio, sentiment_labels):
    """Scatter plot: conf_text vs conf_audio, colored by sentiment polarity.

    Args:
      conf_text, conf_audio: arrays of per-sample confidences
      sentiment_labels: array of 'negative', 'neutral', 'positive' strings
    """
    _ensure_dir()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)

    ax = axes[0]
    sent_colors = {'negative': COLORS['neg'], 'neutral': COLORS['neutral'], 'positive': COLORS['pos']}
    for sent in ['negative', 'neutral', 'positive']:
        mask = np.array(sentiment_labels) == sent
        if mask.sum() == 0:
            continue
        ax.scatter(conf_text[mask], conf_audio[mask], c=sent_colors[sent],
                   label=sent, alpha=0.5, s=12, edgecolors='none')

    ax.set_xlabel('Text Confidence', fontsize=10)
    ax.set_ylabel('Audio Confidence', fontsize=10)
    corr = np.corrcoef(conf_text, conf_audio)[0, 1]
    ax.set_title(f'UBG Confidence: Text vs Audio (r={corr:.3f})', fontsize=11)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.2)
    sent_handles, sent_labels = ax.get_legend_handles_labels()

    ax = axes[1]
    bins = np.linspace(0, 1, 31)
    ax.hist(conf_text, bins=bins, alpha=0.6, color=COLORS['text'], label=f'Text (μ={np.mean(conf_text):.3f})')
    ax.hist(conf_audio, bins=bins, alpha=0.6, color=COLORS['audio'], label=f'Audio (μ={np.mean(conf_audio):.3f})')
    ax.set_xlabel('Confidence', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.set_title('UBG Confidence Distribution', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    fig.legend(sent_handles, sent_labels, loc='lower center',
               bbox_to_anchor=(0.28, 0.02), ncol=3, fontsize=8, markerscale=2,
               framealpha=0.9)
    fig.suptitle(f'{_dataset_label} — UBG Learned Modality Confidence', fontsize=12, y=1.01)
    fig.subplots_adjust(bottom=0.18)
    _save('ubg_confidence.png', tight=False)

def residual_distribution(cal_residuals, test_residuals, q_value, alpha=0.10):
    """Overlaid histogram of calibration and test residuals with quantile marker.

    Args:
      cal_residuals: |y_cal - ŷ_cal|
      test_residuals: |y_test - ŷ_test|
      q_value: conformal quantile (split)
      alpha: significance level
    """
    _ensure_dir()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    bins = np.linspace(0, max(cal_residuals.max(), test_residuals.max()) * 1.1, 50)

    ax.hist(cal_residuals, bins=bins, alpha=0.5, color=COLORS['split'], label=f'Calibration (n={len(cal_residuals)})', density=True)
    ax.hist(test_residuals, bins=bins, alpha=0.5, color=COLORS['adaptive'], label=f'Test (n={len(test_residuals)})', density=True)
    ax.axvline(x=q_value, color='red', linestyle='--', linewidth=1.5, label=f'q={q_value:.3f} (α={alpha:.2f})')

    cal_covered = np.mean(cal_residuals <= q_value) * 100
    test_covered = np.mean(test_residuals <= q_value) * 100
    ax.annotate(f'Cal ≤ q: {cal_covered:.1f}%', xy=(q_value, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] else 0.85),
                xytext=(10, 0), textcoords='offset points', fontsize=8, color=COLORS['split'])
    ax.annotate(f'Test ≤ q: {test_covered:.1f}%', xy=(q_value, ax.get_ylim()[1] * 0.75 if ax.get_ylim()[1] else 0.75),
                xytext=(10, 0), textcoords='offset points', fontsize=8, color=COLORS['adaptive'])

    ax.set_xlabel('Absolute Residual |y − ŷ|', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title(f'{_dataset_label} — Residual Distribution — Calibration vs Test', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    _save('residual_distribution.png')

def conditional_coverage(sentiment_cond, bucket_cond):
    """Bar chart of coverage by sentiment polarity and true-label bucket."""
    def _width_top(*arrays):
        vals = np.concatenate([np.asarray(a, dtype=float).flatten() for a in arrays])
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            return 1.0
        return max(5.0, float(np.ceil(vals.max() + 0.5)))

    def _plot_width(ax, x, w_vals, q1_vals, q3_vals, width_top):
        valid = ~np.isnan(w_vals)
        if valid.any():
            yerr = np.maximum(np.vstack([w_vals[valid] - q1_vals[valid], q3_vals[valid] - w_vals[valid]]), 0)
            ax.errorbar(x[valid], w_vals[valid], yerr=yerr,
                        fmt='D-', color='#333', ecolor='#333', elinewidth=1.2,
                        capsize=4, linewidth=1.5, markersize=5, label='Median width (IQR)')
        ax.set_ylim(0, width_top)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.grid(True, alpha=0.18, axis='y')

    def _finish_coverage_axis(ax):
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
        ax.grid(True, alpha=0.2, axis='y')

    def _coverage_label(c):
        return "N/A" if np.isnan(c) else f"{c:.3f}"

    def _coverage_label_y(c):
        if np.isnan(c):
            return 0.03, 'bottom'
        if c >= 0.88:
            return max(c - 0.08, 0.05), 'top'
        return min(c + 0.02, 0.98), 'bottom'

    def _bucket_color(bucket_label):
        low_text, high_text = bucket_label.strip("[]()").split(",")
        low, high = float(low_text), float(high_text)
        mid = (low + high) / 2.0
        if mid < 0:
            return COLORS['neg']
        if mid > 0:
            return COLORS['pos']
        return COLORS['neutral']

    _ensure_dir()
    fig = plt.figure(figsize=(12, 6))
    outer = fig.add_gridspec(1, 2, wspace=0.32)

    def _panel_axes(slot):
        grid = outer[slot].subgridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.0)
        ax_width = fig.add_subplot(grid[0])
        ax_cov = fig.add_subplot(grid[1], sharex=ax_width)
        ax_width.tick_params(axis='x', labelbottom=False)
        ax_width.spines['bottom'].set_visible(False)
        ax_cov.spines['top'].set_visible(False)
        ax_width.tick_params(bottom=False)
        ax_cov.tick_params(top=False)
        return ax_width, ax_cov

    axw, ax = _panel_axes(0)
    sentiments = ['Negative\n(y<0)', 'Neutral\n(y=0)', 'Positive\n(y>0)']
    sent_names = ['Negative', 'Neutral', 'Positive']
    covs = np.array([sentiment_cond.get(s, {}).get('coverage', np.nan) for s in sent_names], dtype=float)
    counts = [sentiment_cond.get(s, {}).get('count', 0) for s in sent_names]
    s_w = np.array([sentiment_cond.get(s, {}).get('med_width', np.nan) if sentiment_cond.get(s, {}).get('count', 0) else np.nan for s in sent_names], dtype=float)
    s_q1 = np.array([sentiment_cond.get(s, {}).get('q1_width', np.nan) if sentiment_cond.get(s, {}).get('count', 0) else np.nan for s in sent_names], dtype=float)
    s_q3 = np.array([sentiment_cond.get(s, {}).get('q3_width', np.nan) if sentiment_cond.get(s, {}).get('count', 0) else np.nan for s in sent_names], dtype=float)
    x_sent = np.arange(3)
    bars = ax.bar(x_sent, np.nan_to_num(covs, nan=0.0), color=[COLORS['neg'], COLORS['neutral'], COLORS['pos']], edgecolor='white')
    ax.set_xticks(x_sent); ax.set_xticklabels(sentiments, fontsize=9)
    ax.axhline(y=0.90, color='gray', linestyle='--', alpha=0.4)
    for bar, c, cnt in zip(bars, covs, counts):
        y, va = _coverage_label_y(c)
        ax.text(bar.get_x() + bar.get_width() / 2, y,
                f'{_coverage_label(c)}\nn={cnt}', ha='center', va=va, fontsize=9)
    sent_width_top = _width_top(s_w, s_q1, s_q3)
    _plot_width(axw, x_sent, s_w, s_q1, s_q3, sent_width_top)
    axw.set_title('By Sentiment Polarity', fontsize=11)
    axw.set_ylabel('Median Width', fontsize=10)
    axw.legend(fontsize=7, loc='upper right', framealpha=0.9)
    ax.set_ylabel('Coverage', fontsize=10)
    _finish_coverage_axis(ax)

    axw, ax = _panel_axes(1)
    buckets = list(bucket_cond.keys())
    bucket_covs = np.array([bucket_cond.get(b, {}).get('coverage', np.nan) for b in buckets], dtype=float)
    bucket_counts = [bucket_cond.get(b, {}).get('count', 0) for b in buckets]
    bucket_widths = np.array([bucket_cond.get(b, {}).get('med_width', np.nan) if bucket_cond.get(b, {}).get('count', 0) else np.nan for b in buckets], dtype=float)
    q1_w = np.array([bucket_cond.get(b, {}).get('q1_width', np.nan) if bucket_cond.get(b, {}).get('count', 0) else np.nan for b in buckets], dtype=float)
    q3_w = np.array([bucket_cond.get(b, {}).get('q3_width', np.nan) if bucket_cond.get(b, {}).get('count', 0) else np.nan for b in buckets], dtype=float)
    colors_b = [_bucket_color(b) for b in buckets]
    x_bucket = np.arange(len(buckets))
    bars = ax.bar(x_bucket, np.nan_to_num(bucket_covs, nan=0.0), color=colors_b, edgecolor='white')
    ax.axhline(y=0.90, color='gray', linestyle='--', alpha=0.4)
    for i, (bar, c, cnt) in enumerate(zip(bars, bucket_covs, bucket_counts)):
        y, va = _coverage_label_y(c)
        ax.text(bar.get_x() + bar.get_width() / 2, y,
                f'{_coverage_label(c)}\nn={cnt}', ha='center', va=va, fontsize=7)
    ax.set_xticks(x_bucket)
    ax.set_xticklabels(buckets, fontsize=8, rotation=30)
    bucket_width_top = _width_top(bucket_widths, q1_w, q3_w)
    _plot_width(axw, x_bucket, bucket_widths, q1_w, q3_w, bucket_width_top)
    axw.set_title('By True Label Bucket', fontsize=11)
    axw.set_ylabel('Median Width', fontsize=10)
    axw.legend(fontsize=7, loc='upper right', framealpha=0.9)
    ax.set_ylabel('Coverage', fontsize=10)
    _finish_coverage_axis(ax)

    fig.suptitle(f'{_dataset_label} — Conditional Coverage (Adaptive CP, α=0.10)', fontsize=12, y=1.01)
    fig.subplots_adjust(top=0.86, bottom=0.16, left=0.07, right=0.93, wspace=0.32)
    _save('conditional_coverage.png', tight=False)

def prediction_set_sizes(size_distributions, alpha=0.10):
    _ensure_dir()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)
    all_sizes = sorted(set(s for d in size_distributions.values() for s in d.keys()))
    size_color_map = {sz: SET_SIZE_COLORS.get(sz, '#888888') for sz in all_sizes}

    ax = axes[0]
    dist = size_distributions.get(alpha, {})
    sizes_l = sorted(dist.keys())
    counts = [dist[s] for s in sizes_l]
    colors_l = [size_color_map[s] for s in sizes_l]
    ax.bar([str(s) for s in sizes_l], counts, color=colors_l, edgecolor='white',
           label=[f'Size={s}' for s in sizes_l])
    for s, cnt in zip(sizes_l, counts):
        ax.text(str(s), cnt + 1, str(cnt), ha='center', fontsize=9)
    ax.set_xlabel('Prediction Set Size', fontsize=10)
    ax.set_ylabel('Number of Samples', fontsize=10)
    ax.set_title(f'Set Size Distribution (α={alpha:.2f})', fontsize=11)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.2, axis='y')

    ax = axes[1]
    all_alphas = sorted(size_distributions.keys())
    bottom = np.zeros(len(all_alphas))
    for sz in all_sizes:
        vals = [size_distributions[a].get(sz, 0) for a in all_alphas]
        ax.bar([f'{a:.2f}' for a in all_alphas], vals, bottom=bottom, label=f'Size={sz}',
               color=size_color_map[sz], alpha=0.85, edgecolor='white')
        bottom += np.array(vals)
    ax.set_xlabel('Significance Level α', fontsize=10)
    ax.set_ylabel('Number of Samples', fontsize=10)
    ax.set_title('Set Size by α Level', fontsize=11)
    ax.legend(fontsize=7, ncol=2)

    fig.suptitle(f'{_dataset_label} — Classification Conformal — Prediction Set Sizes', fontsize=12, y=1.01)
    _save('prediction_set_sizes.png')

def reliability_diagram(y_pred, y_true, interval_widths, mc_std, n_bins=10, alpha=0.10):
    """Reliability diagram: binned observed MAE vs predicted uncertainty.

    Left: Observed MAE vs binned MC σ with linear fit.
    Right: Coverage vs bin.

    Args:
      y_pred: predicted values
      y_true: true values
      interval_widths: adaptive interval widths
      mc_std: MC dropout standard deviations
      n_bins: number of bins
    """
    _ensure_dir()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)

    yp = np.asarray(y_pred).flatten()
    yt = np.asarray(y_true).flatten()
    w = np.asarray(interval_widths).flatten()
    std = np.asarray(mc_std).flatten()

    bin_edges = np.percentile(std, np.linspace(0, 100, n_bins + 1))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    mae_binned, cov_binned, bin_n = [], [], []
    for i in range(n_bins):
        mask = (std >= bin_edges[i])
        mask &= (std <= bin_edges[i + 1]) if i == n_bins - 1 else (std < bin_edges[i + 1])
        n_b = mask.sum()
        bin_n.append(n_b)
        if n_b == 0:
            mae_binned.append(0)
            cov_binned.append(0)
        else:
            mae_binned.append(np.mean(np.abs(yt[mask] - yp[mask])))
            cov_binned.append(np.mean((yt[mask] >= yp[mask] - w[mask] / 2) &
                                      (yt[mask] <= yp[mask] + w[mask] / 2)))

    ax = axes[0]
    ax.plot(bin_centers, mae_binned, 'o-', color=COLORS['adaptive'], markersize=6,
            linewidth=2, label='Observed MAE')
    mask_nonzero = np.array(bin_n) > 0
    if mask_nonzero.sum() >= 3:
        fit = np.polyfit(bin_centers[mask_nonzero], np.array(mae_binned)[mask_nonzero], 1)
        x_fit = np.linspace(bin_centers[0], bin_centers[-1], 50)
        ax.plot(x_fit, np.polyval(fit, x_fit), '--', color='gray', alpha=0.5,
                linewidth=1, label=f'Linear fit (slope={fit[0]:.2f})')
    ax.set_xlabel('Predicted Uncertainty (MC σ)', fontsize=10)
    ax.set_ylabel('Observed MAE', fontsize=10)
    ax.set_title(f'MAE vs Uncertainty Level ({n_bins} bins)', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    ax = axes[1]
    bars = ax.bar(range(n_bins), cov_binned, color=COLORS['adaptive'], alpha=0.7, edgecolor='white')
    ax.axhline(y=1 - alpha, color='gray', linestyle='--', alpha=0.4, linewidth=1,
               label=f'Target: {1-alpha:.0%}')
    for i, (bar, sz) in enumerate(zip(bars, bin_n)):
        if sz > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f'n={sz}', ha='center', fontsize=6, color='#666')
    ax.set_xlabel('Uncertainty Bin (low → high)', fontsize=10)
    ax.set_ylabel(f'Coverage', fontsize=10)
    ax.set_title(f'Coverage by Uncertainty Level (target: {1-alpha:.0%})', fontsize=11)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.2, axis='y')

    fig.suptitle(f'{_dataset_label} — Reliability Diagram', fontsize=12, y=1.01)
    _save('reliability_diagram.png')

def ubg_confidence_vs_width(conf_text, conf_audio, interval_widths, sentiment_labels):
    """Dual scatter: UBG confidence vs adaptive conformal width.

    Left: conf_text vs width. Right: conf_audio vs width.
    Colored by sentiment polarity. Annotated with correlation coefficients.
    """
    _ensure_dir()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)

    w = np.asarray(interval_widths).flatten()
    ct = np.asarray(conf_text).flatten()
    ca = np.asarray(conf_audio).flatten()
    sent_colors = {'negative': COLORS['neg'], 'neutral': COLORS['neutral'], 'positive': COLORS['pos']}

    for ax, conf, name, corr_val in [
        (axes[0], ct, 'Text', np.corrcoef(ct, w)[0, 1]),
        (axes[1], ca, 'Audio', np.corrcoef(ca, w)[0, 1]),
    ]:
        for sent in ['negative', 'neutral', 'positive']:
            mask = np.array(sentiment_labels) == sent
            if mask.sum() == 0:
                continue
            ax.scatter(conf[mask], w[mask], c=sent_colors[sent],
                       label=sent, alpha=0.2, s=20, edgecolors='none', linewidths=0)

        z = np.polyfit(conf, w, 1)
        x_line = np.linspace(conf.min(), conf.max(), 100)
        ax.plot(x_line, np.polyval(z, x_line), 'k-', linewidth=1.5, alpha=0.5)

        ax.set_xlabel(f'{name} Confidence', fontsize=10)
        ax.set_ylabel('Adaptive Interval Width', fontsize=10)
        ax.set_title(f'{name} Confidence vs Width (r={corr_val:.3f})', fontsize=11)
        ax.grid(True, alpha=0.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.02),
               ncol=3, fontsize=8, markerscale=2, framealpha=0.9)
    fig.suptitle(f'{_dataset_label} — UBG Confidence — Conformal Width Correlation', fontsize=12, y=1.01)
    fig.subplots_adjust(bottom=0.18)
    _save('ubg_confidence_vs_width.png', tight=False)

def mve_pit_histogram(pit_values, dce_ks=None, dce_binned=None):
    _ensure_dir()
    pit = np.asarray(pit_values).flatten()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    bins = np.linspace(0, 1, 21)
    ax.hist(pit, bins=bins, color=COLORS['mve_density'], alpha=0.75, edgecolor='white')
    ax.axhline(y=len(pit) / 20, color='gray', linestyle='--', alpha=0.6)
    label = []
    if dce_ks is not None:
        label.append(f'dCE-KS={dce_ks:.3f}')
    if dce_binned is not None:
        label.append(f'dCE-bin={dce_binned:.3f}')
    ax.set_xlabel('PIT value', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    subtitle = f"\n{' | '.join(label)}" if label else ''
    ax.set_title(f'MVE PIT Histogram{subtitle}', fontsize=11)
    ax.grid(True, alpha=0.2, axis='y')
    fig.suptitle(f'{_dataset_label} — Distributional Calibration (MVE)', fontsize=12, y=1.01)
    _save('mve_pit.png')

def save_all_figures(viz_data):
    """Generate all 8 figures from a single data dictionary.

    viz_data keys (populated during conformal evaluation):
      - coverage_width: dict for fig1
      - calibration_sensitivity: dict for fig2
      - ubg_confidence: (conf_text, conf_audio, sentiment_labels)
      - residuals: (cal_residuals, test_residuals, q_value, alpha)
      - conditional_coverage: (sentiment_cond, bucket_cond)
      - prediction_sets: (size_distributions, alpha)
      - reliability: (y_pred, y_true, widths, mc_std)
      - mve_pit: (pit_values, dce_ks, dce_binned)
    """
    print("\n--- Generating Figures ---")

    if 'coverage_width' in viz_data:
        coverage_width_tradeoff(viz_data['coverage_width'])

    if 'calibration_sensitivity' in viz_data:
        calibration_sensitivity(viz_data['calibration_sensitivity'])

    if 'ubg_confidence' in viz_data:
        conf_t, conf_a, labels = viz_data['ubg_confidence']
        ubg_confidence(conf_t, conf_a, labels)

    if 'residuals' in viz_data:
        cal_r, test_r, q, a = viz_data['residuals']
        residual_distribution(cal_r, test_r, q, a)

    if 'conditional_coverage' in viz_data:
        sent_cond, buck_cond = viz_data['conditional_coverage']
        conditional_coverage(sent_cond, buck_cond)

    if 'prediction_sets' in viz_data:
        dists, a = viz_data['prediction_sets']
        prediction_set_sizes(dists, a)

    if 'reliability' in viz_data:
        yp, yt, w, std = viz_data['reliability']
        reliability_diagram(yp, yt, w, std)

    if 'ubg_width_corr' in viz_data:
        ct, ca, aw, sl = viz_data['ubg_width_corr']
        ubg_confidence_vs_width(ct, ca, aw, sl)

    if 'mve_pit' in viz_data:
        pit, dce_ks, dce_binned = viz_data['mve_pit']
        mve_pit_histogram(pit, dce_ks, dce_binned)

    print("--- All figures saved to figures/ ---")
