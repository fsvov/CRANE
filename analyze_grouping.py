"""Reproduce the grouping and macro-coverage tables from saved per-seed predictions.

Tables covered
--------------
* Deployable grouping (manuscript Table S8): Split, predicted-polarity grouping,
  and MC-sigma tercile grouping, each with mean coverage, mean interval width and
  the worst true-polarity group coverage.
* Macro coverage and the polarity range: unweighted mean of the Negative /
  Neutral / Positive coverage and max-min across those groups, for four CP
  variants (Split, Adaptive, Localized, oracle Mondrian) with ``--macro``.

Conventions (must match the manuscript)
---------------------------------------
* True-polarity groups use ``NEUTRAL_THR[dataset]``: |y| <= 1 on MOSI and MOSEI,
  |y| <= 0.3 on CH-SIMS v2.
* The deployable variants assign *calibration* and *test* groups from a quantity
  available at inference time (predicted polarity or MC-sigma terciles), but the
  reported "worst group" is always the minimum over the *true*-polarity groups,
  so that all rows are comparable with each other and with Table III.

Usage
-----
    python analyze_grouping.py --run-root per_sample/saved_datafix_baseline
    python analyze_grouping.py --run-root ... --datasets mosi mosei sims --alpha 0.10

Each run directory must contain ``seed_*_lr_*/RH_loss.npz`` with the keys
``cal_y, cal_mc_mean, cal_mc_std, test_y, test_mc_mean, test_mc_std``.
"""
import argparse
import glob
import os

import numpy as np

from utils.conformal import (
    NEUTRAL_THR,
    MondrianConformalPredictor,
    SplitConformalPredictor,
    sentiment_group,
)

DEFAULT_RUN_ROOT = os.path.join("per_sample", "saved_datafix_baseline")


def sigma_tercile_groups(cal_std, test_std):
    """Split both calibration and test samples into terciles of calibration sigma."""
    q1, q2 = np.quantile(cal_std, [1 / 3, 2 / 3])

    def assign(s):
        g = np.full_like(s, "mid", dtype=object)
        g[s <= q1] = "low"
        g[s > q2] = "high"
        return g

    return assign(cal_std), assign(test_std)


def worst_true_group(y, lo, up, true_groups):
    """Per-seed worst-group coverage (kept for reference; not used for reporting).

    The manuscript averages each group over seeds first and then takes the
    minimum, because the minimum of per-seed minima is not the minimum of the
    per-group means.
    """
    vals = []
    for g in np.unique(true_groups):
        m = true_groups == g
        if m.sum():
            vals.append(np.mean((y[m] >= lo[m]) & (y[m] <= up[m])))
    return float(min(vals)) if vals else float("nan")


def group_coverages(y, lo, up, groups):
    out = {}
    for g in ("negative", "neutral", "positive"):
        m = groups == g
        out[g] = float(np.mean((y[m] >= lo[m]) & (y[m] <= up[m]))) if m.sum() else float("nan")
    return out


def variant_macro(dataset, runs, alpha):
    """Macro coverage and polarity range for the four CP variants."""
    from utils.conformal import MCAdaptiveConformalPredictor, LocalizedConformalPredictor

    thr = NEUTRAL_THR[dataset]
    out = {}
    for d in runs:
        yc, pc, sc = d["cal_y"], d["cal_mc_mean"], d["cal_mc_std"]
        yt, pt, st = d["test_y"], d["test_mc_mean"], d["test_mc_std"]
        grp = sentiment_group(yt, thr)

        split = SplitConformalPredictor()
        split.calibrate(yc, pc)
        adapt = MCAdaptiveConformalPredictor()
        adapt.calibrate(yc, pc, sc)
        loc = LocalizedConformalPredictor()
        loc.calibrate(yc, pc, sc, np.abs(yc - pc), alpha=alpha)
        mcp = MondrianConformalPredictor()
        mcp.calibrate(yc, pc, sentiment_group(yc, thr))

        intervals = {
            "Split": split.predict(pt, alpha),
            "Adaptive": adapt.predict(pt, st, alpha),
            "Localized": loc.predict(pt, st, alpha),
            "Mondrian": mcp.predict(pt, sentiment_group(yt, thr), alpha),
        }
        for name, (lo, up) in intervals.items():
            hit = (yt >= lo) & (yt <= up)
            per = [float(hit[grp == g].mean()) for g in ("negative", "neutral", "positive")]
            rec = out.setdefault(name, {"cov": [], "per": [], "width": []})
            rec["cov"].append(float(hit.mean()))
            rec["per"].append(per)
            rec["width"].append(float(np.mean(up - lo)))

    summary = {}
    for name, rec in out.items():
        # Average each group over seeds first, then take the range, so the range
        # is on the same footing as the macro mean (a range of per-seed ranges is
        # not).
        g_mean = np.nanmean(np.array(rec["per"], dtype=float), axis=0)
        summary[name] = {
            "cov": float(np.mean(rec["cov"])),
            "macro": float(np.nanmean(g_mean)),
            "range": float(np.nanmax(g_mean) - np.nanmin(g_mean)),
            "width": float(np.mean(rec["width"])),
        }
    return summary


def load_runs(run_root, dataset):
    pattern = os.path.join(run_root, dataset, "seed_*_lr_*", "RH_loss.npz")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no runs matched {pattern}")
    return [dict(np.load(p)) for p in paths]


def evaluate(dataset, runs, alpha):
    thr = NEUTRAL_THR[dataset]
    rows = {"split": [], "pred": [], "sig": []}
    macro = {"split": [], "pred": [], "sig": []}
    for d in runs:
        yc, pc, sc = d["cal_y"], d["cal_mc_mean"], d["cal_mc_std"]
        yt, pt, st = d["test_y"], d["test_mc_mean"], d["test_mc_std"]
        true_groups = sentiment_group(yt, thr)

        # Split CP: one global threshold
        cp = SplitConformalPredictor()
        cp.calibrate(yc, pc)
        split_lo, split_up = cp.predict(pt, alpha)

        # Deployable variant 1: groups assigned by predicted polarity
        cal_g_pred = sentiment_group(pc, thr)
        test_g_pred = sentiment_group(pt, thr)
        pred_cp = MondrianConformalPredictor()
        pred_cp.calibrate(yc, pc, cal_g_pred)
        pred_lo, pred_up = pred_cp.predict(pt, test_g_pred, alpha)

        # Deployable variant 2: groups assigned by MC-sigma terciles
        cal_g_sig, test_g_sig = sigma_tercile_groups(sc, st)
        sig_cp = MondrianConformalPredictor()
        sig_cp.calibrate(yc, pc, cal_g_sig)
        sig_lo, sig_up = sig_cp.predict(pt, test_g_sig, alpha)

        for name, (lo_i, up_i) in {
            "split": (split_lo, split_up),
            "pred": (pred_lo, pred_up),
            "sig": (sig_lo, sig_up),
        }.items():
            cov = float(np.mean((yt >= lo_i) & (yt <= up_i)))
            width = float(np.mean(up_i - lo_i))
            per_group = group_coverages(yt, lo_i, up_i, true_groups)
            rows[name].append([cov, width, per_group])

    # Average each group over seeds first, then take the minimum group and the
    # macro mean, so that "worst group" matches the convention of Table III/S3.
    out = {}
    macro = {}
    for name, recs in rows.items():
        keys = ("negative", "neutral", "positive")
        cov = np.array([[r[0], r[1]] for r in recs], dtype=float)
        grp = np.array([[r[2][k] for k in keys] for r in recs], dtype=float)
        g_mean = np.nanmean(grp, axis=0)
        g_sd = np.nanstd(grp, axis=0, ddof=1)
        j = int(np.nanargmin(g_mean))
        out[name] = {
            "cov": np.nanmean(cov[:, 0]),
            "cov_sd": np.nanstd(cov[:, 0], ddof=1),
            "width": np.nanmean(cov[:, 1]),
            "worst": g_mean[j],
            "worst_sd": g_sd[j],
            "worst_group": keys[j],
            "groups": dict(zip(keys, g_mean)),
        }
        macro[name] = float(np.nanmean(g_mean))

    return out, macro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=DEFAULT_RUN_ROOT)
    ap.add_argument("--datasets", nargs="+", default=["mosi", "mosei", "sims"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--macro", action="store_true",
                    help="also report macro coverage and polarity range for the four CP variants")
    args = ap.parse_args()

    print(f"# alpha = {args.alpha}, run root = {args.run_root}")
    print(f"{'dataset':<7}{'variant':<24}{'Cov':>14}{'Width':>14}{'Worst':>14}{'Macro':>14}")
    for ds in args.datasets:
        runs = load_runs(args.run_root, ds)
        rows, macro = evaluate(ds, runs, args.alpha)
        for name, label in [("split", "Split"), ("pred", "Pred-polarity"), ("sig", "MC-sigma tercile")]:
            r = rows[name]
            print(
                f"{ds:<7}{label:<24}"
                f"{r['cov']:>8.3f}({r['cov_sd']:.3f})"
                f"{r['width']:>7.2f}"
                f"{r['worst']:>8.3f}({r['worst_sd']:.3f})"
                f"{macro[name]:>9.3f}"
                f"   worst={r['worst_group']}"
            )
        print(f"{'':<7}(n_seeds={len(runs)})")
        if args.macro:
            print(f"{'':<7}-- macro / range over the three polarity groups (alpha={args.alpha})")
            for name, v in variant_macro(ds, runs, args.alpha).items():
                print(f"{'':<7}{name:<12} marg={v['cov']:.3f} macro={v['macro']:.3f} "
                      f"range={100*v['range']:.1f}pp width={v['width']:.2f}")


if __name__ == "__main__":
    main()
