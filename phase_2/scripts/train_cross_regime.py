#!/usr/bin/env python3
"""
Cross-regime GNN training script.

Purpose:
    Train the cross-sectional regime classifier on daily graph snapshots built
    from HMM-labeled feature data using the selected cross feature set.

Input:
    - data/features_with_hmm/train_features_2020_2022.parquet
    - data/features_with_hmm/val_features_2023.parquet
    - data/features_with_hmm/test_features_2024.parquet
    - data/features_with_hmm/holdout_features_2025.parquet
    - data/features_with_hmm/selected_features_cross.json

Output:
    - models/cross_regime_gnn.pt
    - models/cross_regime_gnn_metadata.json
    - reports/cross_regime_accuracy.md
    - logs/cross_regime.log

Methods:
    1. Load selected cross features from JSON (source of truth)
    2. Build one dense graph per date across the 13-asset universe
    3. Train a 2-layer graph-conv classifier with class-weighted cross-entropy
    4. Early stop on validation accuracy and evaluate the best checkpoint

Notes:
    - The stored dataset does not contain the full pairwise correlation matrix,
      so graph edges are approximated via feature-space similarity over the
      selected cross-asset features with a 0.3 threshold.
    - A custom PyTorch graph-conv implementation is used because
      `torch_geometric` is not available in the current environment.

Usage:
    python scripts/train_cross_regime.py --epochs 100
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset


LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "cross_regime.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

STATE_NAMES = ["divergent", "neutral", "convergent"]
NUM_CLASSES = 3


@dataclass
class GraphBundle:
    split_name: str
    node_features: np.ndarray
    adjacency: np.ndarray
    node_mask: np.ndarray
    labels: np.ndarray
    dates: list[str]
    tickers: list[str]
    node_presence_counts: dict[str, int]


class CrossRegimeDataset(Dataset):
    def __init__(self, bundle: GraphBundle):
        self.bundle = bundle

    def __len__(self) -> int:
        return len(self.bundle.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.bundle.node_features[idx])
        adj = torch.from_numpy(self.bundle.adjacency[idx])
        mask = torch.from_numpy(self.bundle.node_mask[idx])
        y = torch.tensor(self.bundle.labels[idx], dtype=torch.long)
        return x, adj, mask, y


class MeanGraphConv(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        degree = adjacency.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        aggregated = torch.bmm(adjacency, x) / degree
        out = self.linear(aggregated)
        return out * mask.unsqueeze(-1)


class CrossRegimeGNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim_1: int = 32, hidden_dim_2: int = 16):
        super().__init__()
        self.conv1 = MeanGraphConv(input_dim, hidden_dim_1)
        self.conv2 = MeanGraphConv(hidden_dim_1, hidden_dim_2)
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(hidden_dim_2, 32)
        self.fc2 = nn.Linear(32, NUM_CLASSES)

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.relu(self.conv1(x, adjacency, mask))
        x = self.dropout(x)
        x = torch.relu(self.conv2(x, adjacency, mask))
        node_scores = x.norm(dim=-1) * mask

        pooled = masked_mean_pool(x, mask)
        pooled = torch.relu(self.fc1(pooled))
        logits = self.fc2(pooled)
        return logits, node_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the cross-regime GNN.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--edge-threshold", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BASE_DIR / "models" / "cross_regime_gnn.pt"),
    )
    parser.add_argument(
        "--metadata-path",
        type=str,
        default=str(BASE_DIR / "models" / "cross_regime_gnn_metadata.json"),
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default=str(BASE_DIR / "reports" / "cross_regime_accuracy.md"),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_feature_list() -> tuple[list[str], dict]:
    feature_path = BASE_DIR / "data" / "features_with_hmm" / "selected_features_cross.json"
    assert feature_path.exists(), f"Missing selected feature file: {feature_path}"
    payload = json.loads(feature_path.read_text(encoding="utf-8"))
    feature_cols = payload["features"]
    assert len(feature_cols) == 4, f"Expected 4 selected cross features, found {len(feature_cols)}"
    logger.info("Loaded selected cross features: %s", feature_cols)
    return feature_cols, payload


def load_split(split_name: str) -> pd.DataFrame:
    file_map = {
        "train": "train_features_2020_2022.parquet",
        "val": "val_features_2023.parquet",
        "test": "test_features_2024.parquet",
        "holdout": "holdout_features_2025.parquet",
    }
    path = BASE_DIR / "data" / "features_with_hmm" / file_map[split_name]
    assert path.exists(), f"Missing split file: {path}"
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    logger.info("Loaded %s: %s rows x %s columns", path.name, len(df), len(df.columns))
    return df


def validate_frame(df: pd.DataFrame, feature_cols: list[str], label_col: str, split_name: str) -> None:
    required_cols = ["date", "ticker", label_col] + feature_cols
    missing_cols = sorted(set(required_cols) - set(df.columns))
    assert not missing_cols, f"{split_name}: missing columns {missing_cols}"
    assert len(df) > 0, f"{split_name}: empty dataframe"
    assert not df["date"].isna().any(), f"{split_name}: null dates detected"


def build_ticker_universe(frames: dict[str, pd.DataFrame]) -> list[str]:
    tickers: set[str] = set()
    for df in frames.values():
        tickers.update(df["ticker"].dropna().astype(str).unique().tolist())
    universe = sorted(tickers)
    assert universe, "No tickers found in input frames"
    return universe


def fit_standardizer(train_df: pd.DataFrame, feature_cols: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    means: dict[str, float] = {}
    stds: dict[str, float] = {}

    for feature in feature_cols:
        series = pd.to_numeric(train_df[feature], errors="coerce")
        means[feature] = float(series.mean(skipna=True))
        std_value = float(series.std(skipna=True, ddof=0))
        stds[feature] = std_value if std_value > 1e-8 else 1.0

    return means, stds


def apply_standardizer(
    df: pd.DataFrame,
    feature_cols: list[str],
    means: dict[str, float],
    stds: dict[str, float],
) -> pd.DataFrame:
    out = df.copy()
    for feature in feature_cols:
        out[feature] = (pd.to_numeric(out[feature], errors="coerce") - means[feature]) / stds[feature]
    return out


def compute_similarity_adjacency(features: np.ndarray, mask: np.ndarray, edge_threshold: float) -> np.ndarray:
    num_nodes = len(mask)
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    valid_idx = np.flatnonzero(mask > 0.5)

    if len(valid_idx) == 0:
        return adjacency

    valid_features = features[valid_idx]
    norms = np.linalg.norm(valid_features, axis=1, keepdims=True)
    denom = np.clip(norms @ norms.T, 1e-8, None)
    similarity = np.abs((valid_features @ valid_features.T) / denom)
    similarity = np.where(similarity >= edge_threshold, similarity, 0.0)
    np.fill_diagonal(similarity, 1.0)

    adjacency[np.ix_(valid_idx, valid_idx)] = similarity.astype(np.float32)
    return adjacency


def build_graph_bundle(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    ticker_universe: list[str],
    edge_threshold: float,
    split_name: str,
) -> GraphBundle:
    ticker_to_idx = {ticker: idx for idx, ticker in enumerate(ticker_universe)}
    num_nodes = len(ticker_universe)
    input_dim = len(feature_cols)

    node_features: list[np.ndarray] = []
    adjacency_matrices: list[np.ndarray] = []
    node_masks: list[np.ndarray] = []
    labels: list[int] = []
    dates: list[str] = []
    presence_counts = {ticker: 0 for ticker in ticker_universe}

    ordered = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    for date, group in ordered.groupby("date", sort=True):
        label_series = group[label_col].dropna()
        if label_series.empty:
            continue
        unique_labels = label_series.astype(int).unique()
        assert len(unique_labels) == 1, f"{split_name} {date}: expected one graph label, found {unique_labels.tolist()}"

        x = np.zeros((num_nodes, input_dim), dtype=np.float32)
        mask = np.zeros(num_nodes, dtype=np.float32)

        valid_rows = group.dropna(subset=feature_cols).copy()
        if valid_rows.empty:
            continue

        for _, row in valid_rows.iterrows():
            ticker = str(row["ticker"])
            node_idx = ticker_to_idx[ticker]
            x[node_idx] = row[feature_cols].to_numpy(dtype=np.float32)
            mask[node_idx] = 1.0
            presence_counts[ticker] += 1

        adjacency = compute_similarity_adjacency(x, mask, edge_threshold)

        node_features.append(x)
        adjacency_matrices.append(adjacency)
        node_masks.append(mask)
        labels.append(int(unique_labels[0]))
        dates.append(pd.Timestamp(date).strftime("%Y-%m-%d"))

    assert node_features, f"{split_name}: no valid graph samples created"

    X = np.stack(node_features).astype(np.float32)
    A = np.stack(adjacency_matrices).astype(np.float32)
    M = np.stack(node_masks).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)

    logger.info(
        "%s graphs: %s samples, nodes=%s, input_dim=%s, mean_active_nodes=%.2f",
        split_name,
        len(y),
        num_nodes,
        input_dim,
        float(M.sum(axis=1).mean()),
    )

    return GraphBundle(
        split_name=split_name,
        node_features=X,
        adjacency=A,
        node_mask=M,
        labels=y,
        dates=dates,
        tickers=ticker_universe,
        node_presence_counts=presence_counts,
    )


def compute_class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(labels, minlength=num_classes)
    assert np.all(counts > 0), f"Each class must appear in training data, counts={counts.tolist()}"
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights.astype(np.float32)


def build_loader(bundle: GraphBundle, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = CrossRegimeDataset(bundle)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (x * mask.unsqueeze(-1)).sum(dim=1) / denom


def train_one_epoch(
    model: CrossRegimeGNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for features, adjacency, mask, labels in loader:
        features = features.to(device)
        adjacency = adjacency.to(device)
        mask = mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits, _ = model(features, adjacency, mask)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item()) * len(labels)
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_samples += len(labels)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


def evaluate_model(
    model: CrossRegimeGNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    node_scores: list[np.ndarray] = []
    node_masks: list[np.ndarray] = []

    with torch.no_grad():
        for features, adjacency, mask, labels in loader:
            features = features.to(device)
            adjacency = adjacency.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            logits, scores = model(features, adjacency, mask)
            loss = criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            total_loss += float(loss.item()) * len(labels)
            total_correct += int((preds == labels).sum().item())
            total_samples += len(labels)

            predictions.append(preds.cpu().numpy())
            probabilities.append(probs.cpu().numpy())
            node_scores.append(scores.cpu().numpy())
            node_masks.append(mask.cpu().numpy())

    y_pred = np.concatenate(predictions)
    y_prob = np.concatenate(probabilities)
    score_matrix = np.concatenate(node_scores)
    mask_matrix = np.concatenate(node_masks)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "node_scores": score_matrix,
        "node_masks": mask_matrix,
    }


def build_classification_report_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=STATE_NAMES,
        zero_division=0,
        output_dict=True,
    )
    return pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "label"})


def compute_transition_accuracy(labels: np.ndarray, preds: np.ndarray) -> float:
    assert len(labels) == len(preds), "Transition inputs must align"
    if len(labels) < 2:
        return 0.0

    actual_transition = labels[1:] != labels[:-1]
    predicted_transition = preds[1:] != preds[:-1]
    return float((actual_transition == predicted_transition).mean())


def format_table_block(df: pd.DataFrame, float_precision: int = 4) -> str:
    if df.empty:
        return "```text\n(no rows)\n```\n"
    table = df.copy()
    float_cols = table.select_dtypes(include=[np.number]).columns
    for col in float_cols:
        table[col] = table[col].map(lambda x: f"{x:.{float_precision}f}" if pd.notna(x) else "nan")
    return f"```text\n{table.to_string(index=False)}\n```\n"


def summarize_node_importance(
    node_scores: np.ndarray,
    node_masks: np.ndarray,
    ticker_universe: list[str],
) -> pd.DataFrame:
    valid_mask = node_masks > 0.5
    score_sums = np.where(valid_mask, node_scores, 0.0).sum(axis=0)
    counts = valid_mask.sum(axis=0)
    mean_scores = np.divide(
        score_sums,
        counts,
        out=np.full(len(ticker_universe), np.nan, dtype=np.float64),
        where=counts > 0,
    )
    summary = pd.DataFrame(
        {
            "ticker": ticker_universe,
            "mean_node_score": mean_scores,
        }
    ).sort_values("mean_node_score", ascending=False)
    return summary.head(10).reset_index(drop=True)


def summarize_edge_strength(bundle: GraphBundle) -> pd.DataFrame:
    adjacency = bundle.adjacency
    node_mask = bundle.node_mask
    rows: list[dict[str, float | str]] = []

    for i, ticker_i in enumerate(bundle.tickers):
        for j in range(i + 1, len(bundle.tickers)):
            ticker_j = bundle.tickers[j]
            valid_pair = (node_mask[:, i] > 0.5) & (node_mask[:, j] > 0.5)
            if not valid_pair.any():
                continue
            weights = adjacency[valid_pair, i, j]
            non_zero = weights[weights > 0]
            if len(non_zero) == 0:
                continue
            rows.append(
                {
                    "ticker_i": ticker_i,
                    "ticker_j": ticker_j,
                    "mean_edge_weight": float(non_zero.mean()),
                    "edge_support": int(len(non_zero)),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["ticker_i", "ticker_j", "mean_edge_weight", "edge_support"])

    return (
        pd.DataFrame(rows)
        .sort_values(["mean_edge_weight", "edge_support"], ascending=[False, False])
        .head(10)
        .reset_index(drop=True)
    )


def summarize_graph_density(bundle: GraphBundle) -> pd.DataFrame:
    densities: list[float] = []
    active_nodes: list[float] = []

    for adjacency, mask in zip(bundle.adjacency, bundle.node_mask):
        active = int(mask.sum())
        active_nodes.append(float(active))
        if active <= 1:
            densities.append(0.0)
            continue
        sub_adj = adjacency[mask > 0.5][:, mask > 0.5]
        edge_count = float(np.count_nonzero(np.triu(sub_adj, k=1)))
        possible_edges = active * (active - 1) / 2
        densities.append(edge_count / possible_edges if possible_edges else 0.0)

    return pd.DataFrame(
        {
            "mean_active_nodes": [float(np.mean(active_nodes))],
            "min_active_nodes": [float(np.min(active_nodes))],
            "max_active_nodes": [float(np.max(active_nodes))],
            "mean_edge_density": [float(np.mean(densities))],
        }
    )


def save_metadata(
    metadata_path: Path,
    feature_cols: list[str],
    selected_payload: dict,
    ticker_universe: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    class_weights: np.ndarray,
    bundles: dict[str, GraphBundle],
    args: argparse.Namespace,
    best_epoch: int,
    best_val_accuracy: float,
) -> None:
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feature_cols": feature_cols,
        "selected_feature_payload": selected_payload,
        "ticker_universe": ticker_universe,
        "num_nodes": len(ticker_universe),
        "num_classes": NUM_CLASSES,
        "state_names": STATE_NAMES,
        "edge_threshold": args.edge_threshold,
        "graph_construction_note": "Adjacency approximated with abs cosine similarity over selected cross features.",
        "class_weights": {STATE_NAMES[i]: float(class_weights[i]) for i in range(NUM_CLASSES)},
        "standardizer_mean": means,
        "standardizer_std": stds,
        "training_args": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "patience": args.patience,
            "seed": args.seed,
        },
        "graph_counts": {split: int(len(bundle.labels)) for split, bundle in bundles.items()},
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved %s", metadata_path)


def generate_report(
    report_path: Path,
    feature_cols: list[str],
    selected_payload: dict,
    ticker_universe: list[str],
    class_weights: np.ndarray,
    history: list[dict],
    metrics_by_split: dict[str, dict],
    bundles: dict[str, GraphBundle],
    best_epoch: int,
    model_path: Path,
    metadata_path: Path,
    edge_threshold: float,
) -> None:
    report: list[str] = []
    report.append("# Cross Regime Training Report\n")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    report.append("## Summary\n")
    report.append(f"- Selected features: {', '.join(feature_cols)}\n")
    report.append(f"- Ticker universe ({len(ticker_universe)}): {', '.join(ticker_universe)}\n")
    report.append("- Architecture: GraphConv(32) -> GraphConv(16) -> Dense(32) -> Dense(3)\n")
    report.append(f"- Edge threshold: {edge_threshold:.2f}\n")
    report.append("- Graph construction note: pairwise edges are approximated with abs cosine similarity over selected cross features because the stored pairwise correlation matrix is unavailable.\n")
    report.append(f"- Best epoch: {best_epoch}\n")
    report.append(f"- Saved model: {model_path}\n")
    report.append(f"- Saved metadata: {metadata_path}\n")
    for split_name, bundle in bundles.items():
        report.append(f"- {split_name} graphs: {len(bundle.labels)}\n")
    report.append("\n")

    report.append("## Selected Feature Context\n")
    payload_df = pd.DataFrame({"feature": feature_cols})
    report.append(format_table_block(payload_df, 0))

    report.append("## Class Weights\n")
    class_weight_df = pd.DataFrame(
        {
            "state": STATE_NAMES,
            "class_weight": class_weights,
        }
    )
    report.append(format_table_block(class_weight_df))

    report.append("## Training History\n")
    history_df = pd.DataFrame(history)
    report.append(format_table_block(history_df))

    for split_name, bundle in bundles.items():
        report.append(f"## {split_name.title()} Graph Structure\n")
        density_df = summarize_graph_density(bundle)
        report.append(format_table_block(density_df))

        presence_df = (
            pd.DataFrame(
                {
                    "ticker": bundle.tickers,
                    "presence_count": [bundle.node_presence_counts[ticker] for ticker in bundle.tickers],
                }
            )
            .sort_values("presence_count", ascending=False)
            .reset_index(drop=True)
        )
        report.append("Node presence counts:\n")
        report.append(format_table_block(presence_df, 0))

        report.append("Top structural edges:\n")
        report.append(format_table_block(summarize_edge_strength(bundle)))

    for split_name, metrics in metrics_by_split.items():
        report.append(f"## {split_name.title()} Metrics\n")
        report.append(f"- Loss: {metrics['loss']:.4f}\n")
        report.append(f"- Accuracy: {metrics['accuracy']:.4f}\n")
        report.append(f"- Transition accuracy: {metrics['transition_accuracy']:.4f}\n")

        confusion_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=STATE_NAMES,
            columns=STATE_NAMES,
        ).reset_index().rename(columns={"index": "actual"})
        report.append("Confusion matrix:\n")
        report.append(format_table_block(confusion_df, 0))

        report.append("Precision / recall per class:\n")
        report.append(format_table_block(metrics["classification_report"]))

        report.append("Top node importance:\n")
        report.append(format_table_block(metrics["node_importance"]))

    report_path.write_text("".join(report), encoding="utf-8")
    logger.info("Saved %s", report_path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    logger.info("=" * 80)
    logger.info("CROSS REGIME GNN TRAINING")
    logger.info("=" * 80)
    logger.info("Device: %s", device)

    model_path = Path(args.model_path)
    metadata_path = Path(args.metadata_path)
    report_path = Path(args.report_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    feature_cols, selected_payload = load_feature_list()
    label_col = "cross_regime_label"

    raw_splits = {split: load_split(split) for split in ["train", "val", "test", "holdout"]}
    for split_name, df in raw_splits.items():
        validate_frame(df, feature_cols, label_col, split_name)

    ticker_universe = build_ticker_universe(raw_splits)
    means, stds = fit_standardizer(raw_splits["train"], feature_cols)
    scaled_splits = {
        split: apply_standardizer(df, feature_cols, means, stds)
        for split, df in raw_splits.items()
    }

    bundles = {
        split: build_graph_bundle(
            df=df,
            feature_cols=feature_cols,
            label_col=label_col,
            ticker_universe=ticker_universe,
            edge_threshold=args.edge_threshold,
            split_name=split,
        )
        for split, df in scaled_splits.items()
    }

    train_loader = build_loader(bundles["train"], args.batch_size, shuffle=True)
    eval_loaders = {
        split: build_loader(bundle, args.batch_size, shuffle=False)
        for split, bundle in bundles.items()
    }

    class_weights = compute_class_weights(bundles["train"].labels, NUM_CLASSES)
    logger.info("Class weights: %s", {STATE_NAMES[i]: round(float(class_weights[i]), 4) for i in range(NUM_CLASSES)})

    model = CrossRegimeGNN(input_dim=len(feature_cols)).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_state_dict = None
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_eval = evaluate_model(model, eval_loaders["val"], criterion, device)

        epoch_row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_eval["loss"],
            "val_accuracy": val_eval["accuracy"],
        }
        history.append(epoch_row)

        logger.info(
            "Epoch %03d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
            epoch,
            train_metrics["loss"],
            train_metrics["accuracy"],
            val_eval["loss"],
            val_eval["accuracy"],
        )

        improved = False
        if val_eval["accuracy"] > best_val_accuracy:
            improved = True
        elif abs(val_eval["accuracy"] - best_val_accuracy) < 1e-8 and val_eval["loss"] < best_val_loss:
            improved = True

        if improved:
            best_val_accuracy = float(val_eval["accuracy"])
            best_val_loss = float(val_eval["loss"])
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state_dict, model_path)
            patience_counter = 0
            logger.info("Saved improved checkpoint to %s", model_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("Early stopping triggered at epoch %d", epoch)
                break

    assert best_state_dict is not None, "Training failed to produce a valid checkpoint"
    model.load_state_dict(best_state_dict)
    model.to(device)

    metrics_by_split: dict[str, dict] = {}
    for split_name, loader in eval_loaders.items():
        eval_result = evaluate_model(model, loader, criterion, device)
        bundle = bundles[split_name]
        class_report_df = build_classification_report_df(bundle.labels, eval_result["y_pred"])
        conf_matrix = confusion_matrix(bundle.labels, eval_result["y_pred"], labels=list(range(NUM_CLASSES)))
        transition_accuracy = compute_transition_accuracy(bundle.labels, eval_result["y_pred"])
        node_importance = summarize_node_importance(
            eval_result["node_scores"],
            eval_result["node_masks"],
            ticker_universe,
        )

        metrics_by_split[split_name] = {
            "loss": float(eval_result["loss"]),
            "accuracy": float(eval_result["accuracy"]),
            "transition_accuracy": transition_accuracy,
            "classification_report": class_report_df,
            "confusion_matrix": conf_matrix,
            "node_importance": node_importance,
        }

    save_metadata(
        metadata_path=metadata_path,
        feature_cols=feature_cols,
        selected_payload=selected_payload,
        ticker_universe=ticker_universe,
        means=means,
        stds=stds,
        class_weights=class_weights,
        bundles=bundles,
        args=args,
        best_epoch=best_epoch,
        best_val_accuracy=best_val_accuracy,
    )
    generate_report(
        report_path=report_path,
        feature_cols=feature_cols,
        selected_payload=selected_payload,
        ticker_universe=ticker_universe,
        class_weights=class_weights,
        history=history,
        metrics_by_split=metrics_by_split,
        bundles=bundles,
        best_epoch=best_epoch,
        model_path=model_path,
        metadata_path=metadata_path,
        edge_threshold=args.edge_threshold,
    )

    logger.info("Best validation accuracy: %.4f at epoch %d", best_val_accuracy, best_epoch)
    logger.info("Test accuracy: %.4f", metrics_by_split["test"]["accuracy"])
    logger.info("Holdout accuracy: %.4f", metrics_by_split["holdout"]["accuracy"])
    logger.info("=" * 80)
    logger.info("CROSS REGIME TRAINING COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
