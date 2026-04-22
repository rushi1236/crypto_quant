import numpy as np
import pandas as pd
import torch

from scripts.train_trend_regime import (
    NUM_CLASSES,
    TrendRegimeLSTM,
    build_sequence_bundle,
    compute_class_weights,
)


def test_build_sequence_bundle_skips_nan_windows_and_labels():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=7, freq="D"),
            "ticker": ["BTC-USDT"] * 7,
            "f1": [0.1, 0.2, 0.3, 0.4, 0.5, np.nan, 0.7],
            "f2": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
            "trend_regime_label": [0, 1, 2, 3, 4, 2, pd.NA],
        }
    )

    bundle = build_sequence_bundle(
        df=df,
        feature_cols=["f1", "f2"],
        label_col="trend_regime_label",
        seq_len=4,
        split_name="train",
    )

    assert bundle.features.shape == (2, 4, 2)
    assert bundle.labels.tolist() == [3, 4]
    assert bundle.end_dates == ["2024-01-04", "2024-01-05"]


def test_compute_class_weights_inverse_frequency():
    labels = np.array([0, 0, 1, 2, 2, 3, 4], dtype=np.int64)
    weights = compute_class_weights(labels, NUM_CLASSES)

    assert weights.shape == (NUM_CLASSES,)
    assert weights[1] > weights[0]
    assert weights[4] > weights[2]


def test_trend_regime_model_forward_shape():
    model = TrendRegimeLSTM(input_dim=4)
    inputs = torch.randn(3, 60, 4)
    logits, attention = model(inputs)

    assert logits.shape == (3, NUM_CLASSES)
    assert attention.shape == (3, 60, 60)
