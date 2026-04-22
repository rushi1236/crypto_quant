import numpy as np
import pandas as pd
import torch

from scripts.train_vol_regime import (
    NUM_CLASSES,
    VolRegimeLSTM,
    build_sequence_bundle,
    compute_class_weights,
)


def test_build_sequence_bundle_skips_nan_windows_and_labels():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "ticker": ["BTC-USDT"] * 6,
            "f1": [0.1, 0.2, 0.3, 0.4, np.nan, 0.6],
            "f2": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
            "vol_regime_label": [0, 1, 2, 3, 1, pd.NA],
        }
    )

    bundle = build_sequence_bundle(
        df=df,
        feature_cols=["f1", "f2"],
        label_col="vol_regime_label",
        seq_len=3,
        split_name="train",
    )

    assert bundle.features.shape == (2, 3, 2)
    assert bundle.labels.tolist() == [2, 3]
    assert bundle.end_dates == ["2024-01-03", "2024-01-04"]


def test_compute_class_weights_inverse_frequency():
    labels = np.array([0, 0, 1, 2, 2, 2, 3], dtype=np.int64)
    weights = compute_class_weights(labels, NUM_CLASSES)

    assert weights.shape == (NUM_CLASSES,)
    assert weights[3] > weights[0]
    assert weights[1] > weights[2]


def test_vol_regime_model_forward_shape():
    model = VolRegimeLSTM(input_dim=5)
    inputs = torch.randn(4, 30, 5)
    logits, attention = model(inputs)

    assert logits.shape == (4, NUM_CLASSES)
    assert attention.shape == (4, 30)
