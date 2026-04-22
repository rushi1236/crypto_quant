import numpy as np
import pandas as pd
import torch

from scripts.train_cross_regime import (
    NUM_CLASSES,
    CrossRegimeGNN,
    build_graph_bundle,
    compute_class_weights,
)


def test_build_graph_bundle_creates_dense_masked_graphs():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-02",
                ]
            ),
            "ticker": ["BTC-USDT", "ETH-USDT", "BTC-USDT", "ETH-USDT", "SOL-USDT"],
            "f1": [0.2, 0.3, 0.4, 0.5, np.nan],
            "f2": [1.0, 0.8, 1.1, 0.9, 0.7],
            "cross_regime_label": [0, 0, 1, 1, 1],
        }
    )

    bundle = build_graph_bundle(
        df=df,
        feature_cols=["f1", "f2"],
        label_col="cross_regime_label",
        ticker_universe=["BTC-USDT", "ETH-USDT", "SOL-USDT"],
        edge_threshold=0.3,
        split_name="train",
    )

    assert bundle.node_features.shape == (2, 3, 2)
    assert bundle.adjacency.shape == (2, 3, 3)
    assert bundle.node_mask.tolist() == [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    assert bundle.labels.tolist() == [0, 1]
    assert bundle.dates == ["2024-01-01", "2024-01-02"]
    assert np.allclose(np.diagonal(bundle.adjacency[0]), [1.0, 1.0, 0.0])


def test_compute_class_weights_inverse_frequency():
    labels = np.array([0, 0, 1, 1, 1, 2], dtype=np.int64)
    weights = compute_class_weights(labels, NUM_CLASSES)

    assert weights.shape == (NUM_CLASSES,)
    assert weights[2] > weights[1]
    assert weights[0] > weights[1]


def test_cross_regime_model_forward_shape():
    model = CrossRegimeGNN(input_dim=4)
    features = torch.randn(2, 5, 4)
    adjacency = torch.eye(5).repeat(2, 1, 1)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.float32)

    logits, node_scores = model(features, adjacency, mask)

    assert logits.shape == (2, NUM_CLASSES)
    assert node_scores.shape == (2, 5)
