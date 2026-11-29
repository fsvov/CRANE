import numpy as np

from utils.conformal import (
    ClassificationConformalPredictor,
    DensityScorePredictor,
    LocalizedConformalPredictor,
    compute_dce,
    conditional_coverage_by_sentiment,
    conditional_coverage_by_bucket,
    map_to_7class,
    map_to_5class_sims,
)


def test_conditional_bucket_uses_true_labels_and_marks_empty_buckets_nan():
    y_true = np.array([-2.5, -1.5, -0.5, 0.5, 1.5])
    y_pred = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    lower = y_true - 0.1
    upper = y_true + 0.1

    buckets = conditional_coverage_by_bucket(
        y_pred, y_true, lower, upper, label_range=3.0
    )

    assert buckets["[-3.0,-2.0)"]["count"] == 1
    assert buckets["[-3.0,-2.0)"]["coverage"] == 1.0
    assert buckets["[2.0,3.0]"]["count"] == 0
    assert np.isnan(buckets["[2.0,3.0]"]["coverage"])


def test_classification_conformal_calibrates_against_mapped_class_centers():
    cp = ClassificationConformalPredictor(class_mapper=map_to_7class)
    cp.calibrate(np.array([2.6]), np.array([2.0]))
    pred_set = cp.predict(np.array([2.0]), alpha=0.1)[0]

    assert pred_set == [1, 2, 3]


def test_empty_sentiment_group_is_marked_nan_not_zero_coverage():
    y_true = np.array([-1.0, -0.5])
    y_pred = np.array([-1.0, -0.5])
    lower = y_true - 0.1
    upper = y_true + 0.1

    groups = conditional_coverage_by_sentiment(y_true, y_pred, lower, upper)

    assert groups["Negative"]["coverage"] == 1.0
    assert groups["Neutral"]["count"] == 0
    assert np.isnan(groups["Neutral"]["coverage"])


def test_sims_minus_point_one_maps_to_neutral_class():
    mapped = map_to_5class_sims(np.array([-0.1, 0.0]))

    assert np.array_equal(mapped, np.array([0.0, 0.0]))


def test_localized_conformal_uses_raw_prediction_scale_for_interval_center():
    cal_true = np.array([9.0, 11.0, 9.5, 10.5])
    cal_pred = np.array([10.0, 10.0, 10.0, 10.0])
    cal_std = np.array([0.1, 0.2, 0.1, 0.2])
    scores = np.abs(cal_true - cal_pred)

    cp = LocalizedConformalPredictor(kernel_bandwidth=1.0)
    cp.calibrate(cal_true, cal_pred, cal_std, scores)
    lo, up = cp.predict(np.array([10.0]), np.array([0.1]), alpha=0.1)

    assert lo[0] < 10.0 < up[0]
    assert lo[0] > 8.0


def test_density_score_predictor_uses_conformal_index_without_interpolation():
    cp = DensityScorePredictor(sigma_clip=0.0)
    cp._cal_scores = np.array([0.0, 1.0, 100.0])
    cp._n_cal = 3

    lo, up = cp.predict(np.array([0.0]), np.array([0.0]), alpha=0.5)

    assert np.isclose(up[0] - lo[0], 2 * np.sqrt(2.0))


def test_compute_dce_returns_pit_values_and_bounded_scores():
    result = compute_dce(
        np.array([-1.0, 0.0, 1.0]),
        np.array([-1.0, 0.0, 1.0]),
        np.zeros(3),
    )

    assert 0.0 <= result["dce_ks"] <= 1.0
    assert 0.0 <= result["dce_binned"] <= 2.0
    assert result["pit_values"].shape == (3,)


if __name__ == "__main__":
    test_conditional_bucket_uses_true_labels_and_marks_empty_buckets_nan()
    test_classification_conformal_calibrates_against_mapped_class_centers()
    test_empty_sentiment_group_is_marked_nan_not_zero_coverage()
    test_sims_minus_point_one_maps_to_neutral_class()
    test_localized_conformal_uses_raw_prediction_scale_for_interval_center()
    test_density_score_predictor_uses_conformal_index_without_interpolation()
    test_compute_dce_returns_pit_values_and_bounded_scores()
    print("ok")
