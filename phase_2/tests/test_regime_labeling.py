import pandas as pd

from scripts.generate_regime_labels import (
    apply_cross_regime_labels,
    compute_forward_returns,
    smooth_label_array,
)


def test_compute_forward_returns_respects_ticker_boundaries():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                ]
            ),
            "ticker": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
            "close": [10.0, 12.0, 15.0, 20.0, 22.0, 26.0],
        }
    )

    forward = compute_forward_returns(df, horizon=1)

    assert round(float(forward.iloc[0]), 6) == 0.2
    assert round(float(forward.iloc[1]), 6) == 0.25
    assert pd.isna(forward.iloc[2])
    assert round(float(forward.iloc[3]), 6) == 0.1
    assert round(float(forward.iloc[4]), 6) == round((26.0 - 22.0) / 22.0, 6)
    assert pd.isna(forward.iloc[5])


def test_smooth_label_array_uses_centered_mode():
    values = pd.Series([2.0, 3.0, 2.0]).to_numpy()
    smoothed = smooth_label_array(values, window=3)
    assert smoothed.tolist() == [2.0, 2.0, 2.0]


def test_apply_cross_regime_labels_smooths_across_days():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-03",
                ]
            ),
            "ticker": ["AAA", "BBB", "AAA", "BBB", "AAA", "BBB"],
            "average_pairwise_correlation": [0.1, 0.1, 0.9, 0.9, 0.1, 0.1],
            "pca_pc1_explained_variance": [0.4, 0.4, 0.9, 0.9, 0.4, 0.4],
        }
    )

    labeled = apply_cross_regime_labels(df, p25=0.2, p75=0.8, smoothing_window=3)

    assert labeled["cross_regime_label"].astype("Int64").tolist() == [0, 0, 0, 0, 0, 0]
    assert labeled["cross_regime_prob_divergent"].tolist() == [1.0] * 6
    assert labeled["cross_regime_prob_neutral"].tolist() == [0.0] * 6
    assert labeled["cross_regime_prob_convergent"].tolist() == [0.0] * 6
