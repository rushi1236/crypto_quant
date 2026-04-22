#!/usr/bin/env python3
"""
Trend regime LSTM training script.

Purpose:
    Train the directional regime classifier on HMM-labeled feature data using
    the selected feature set from feature selection.

Input:
    - data/features_with_hmm/train_features_2020_2022.parquet
    - data/features_with_hmm/val_features_2023.parquet
    - data/features_with_hmm/test_features_2024.parquet
    - data/features_with_hmm/holdout_features_2025.parquet
    - data/features_with_hmm/selected_features_trend.json

Output:
    - models/trend_regime_lstm.pt
    - models/trend_regime_lstm_metadata.json
    - reports/trend_regime_accuracy.md
    - logs/trend_regime.log

Methods:
    1. Load selected trend features from JSON (source of truth)
    2. Build 60-day per-ticker LSTM sequences
    3. Train multi-head-attention LSTM with class-weighted cross-entropy
    4. Early stop on validation accuracy and evaluate best checkpoint

Usage:
    python scripts/train_trend_regime.py --epochs 100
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
        logging.FileHandler(LOGS_DIR / "trend_regime.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

STATE_NAMES = ["strong_bear", "weak_bear", "sideways", "weak_bull", "strong_bull"]
NUM_CLASSES = 5


@dataclass
class SequenceBundle:
    split_name: str
    features: np.ndarray
    labels: np.ndarray
    tickers: list[str]
    end_dates: list[str]


class TrendRegimeDataset(Dataset):
    def __init__(self, bundle: SequenceBundle):
        self.bundle = bundle

    def __len__(self) -> int:
        return len(self.bundle.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.bundle.features[idx])
        y = torch.tensor(self.bundle.labels[idx], dtype=torch.long)
        return x, y


class TrendRegimeLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim_1: int = 128,
        hidden_dim_2: int = 64,
        num_heads: int = 4,
    ):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_dim_1, batch_first=True)
        self.sequence_dropout = nn.Dropout(0.2)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim_1,
            num_heads=num_heads,
            dropout=0.2,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(hidden_dim_1)
        self.lstm2 = nn.LSTM(hidden_dim_1, hidden_dim_2, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim_2, 32)
        self.fc_dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, _ = self.lstm1(x)
        x = self.sequence_dropout(x)
        attn_out, attn_weights = self.attention(
            x,
            x,
            x,
            need_weights=True,
            average_attn_weights=True,
        )
        x = self.attention_norm(x + attn_out)
        x, _ = self.lstm2(x)
        x = self.sequence_dropout(x)
        last_hidden = x[:, -1, :]
        x = torch.relu(self.fc1(last_hidden))
        x = self.fc_dropout(x)
        logits = self.fc2(x)
        return logits, attn_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the trend regime LSTM.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seq-len", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BASE_DIR / "models" / "trend_regime_lstm.pt"),
    )
    parser.add_argument(
        "--metadata-path",
        type=str,
        default=str(BASE_DIR / "models" / "trend_regime_lstm_metadata.json"),
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default=str(BASE_DIR / "reports" / "trend_regime_accuracy.md"),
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
    feature_path = BASE_DIR / "data" / "features_with_hmm" / "selected_features_trend.json"
    assert feature_path.exists(), f"Missing selected feature file: {feature_path}"
    payload = json.loads(feature_path.read_text(encoding="utf-8"))
    feature_cols = payload["features"]
    assert len(feature_cols) == 4, f"Expected 4 selected trend features, found {len(feature_cols)}"
    logger.info("Loaded selected trend features: %s", feature_cols)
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


def build_sequence_bundle(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    seq_len: int,
    split_name: str,
) -> SequenceBundle:
    assert seq_len > 1, "Sequence length must be greater than 1"
    ordered = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    sequences: list[np.ndarray] = []
    labels: list[int] = []
    tickers: list[str] = []
    end_dates: list[str] = []

    for ticker, group in ordered.groupby("ticker", sort=False):
        feature_values = group[feature_cols].to_numpy(dtype=np.float32)
        label_values = group[label_col].to_numpy()
        date_values = group["date"].dt.strftime("%Y-%m-%d").tolist()

        if len(group) < seq_len:
            continue

        for end_idx in range(seq_len - 1, len(group)):
            window = feature_values[end_idx - seq_len + 1 : end_idx + 1]
            label = label_values[end_idx]

            if not np.isfinite(window).all():
                continue
            if pd.isna(label):
                continue

            sequences.append(window)
            labels.append(int(label))
            tickers.append(str(ticker))
            end_dates.append(date_values[end_idx])

    assert sequences, f"{split_name}: no valid sequences created"
    X = np.stack(sequences).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)

    logger.info(
        "%s sequences: %s samples, seq_len=%s, input_dim=%s",
        split_name,
        len(y),
        seq_len,
        X.shape[-1],
    )

    return SequenceBundle(
        split_name=split_name,
        features=X,
        labels=y,
        tickers=tickers,
        end_dates=end_dates,
    )


def compute_class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(labels, minlength=num_classes)
    assert np.all(counts > 0), f"Each class must appear in training data, counts={counts.tolist()}"
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights.astype(np.float32)


def build_loader(bundle: SequenceBundle, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TrendRegimeDataset(bundle)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def train_one_epoch(
    model: TrendRegimeLSTM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits, _ = model(features)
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
    model: TrendRegimeLSTM,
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
    attention_weights: list[np.ndarray] = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            logits, attn = model(features)
            loss = criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            total_loss += float(loss.item()) * len(labels)
            total_correct += int((preds == labels).sum().item())
            total_samples += len(labels)

            predictions.append(preds.cpu().numpy())
            probabilities.append(probs.cpu().numpy())
            attention_weights.append(attn.cpu().numpy())

    y_pred = np.concatenate(predictions)
    y_prob = np.concatenate(probabilities)
    attn = np.concatenate(attention_weights)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "attention": attn,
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


def compute_transition_accuracy(labels: np.ndarray, preds: np.ndarray, tickers: list[str]) -> float:
    assert len(labels) == len(preds) == len(tickers), "Transition inputs must align"
    total = 0
    correct = 0

    for idx in range(1, len(labels)):
        if tickers[idx] != tickers[idx - 1]:
            continue
        total += 1
        actual_transition = int(labels[idx] != labels[idx - 1])
        predicted_transition = int(preds[idx] != preds[idx - 1])
        correct += int(actual_transition == predicted_transition)

    return float(correct / total) if total else 0.0


def format_table_block(df: pd.DataFrame, float_precision: int = 4) -> str:
    if df.empty:
        return "```text\n(no rows)\n```\n"
    table = df.copy()
    float_cols = table.select_dtypes(include=[np.number]).columns
    for col in float_cols:
        table[col] = table[col].map(lambda x: f"{x:.{float_precision}f}" if pd.notna(x) else "nan")
    return f"```text\n{table.to_string(index=False)}\n```\n"


def summarize_attention(attention_matrix: np.ndarray) -> pd.DataFrame:
    mean_attention = attention_matrix.mean(axis=(0, 1))
    lags = np.arange(len(mean_attention) - 1, -1, -1)
    summary = pd.DataFrame(
        {
            "lag_days": lags,
            "mean_attention": mean_attention,
        }
    ).sort_values("mean_attention", ascending=False)
    return summary.head(10).reset_index(drop=True)


def save_metadata(
    metadata_path: Path,
    feature_cols: list[str],
    selected_payload: dict,
    means: dict[str, float],
    stds: dict[str, float],
    class_weights: np.ndarray,
    bundles: dict[str, SequenceBundle],
    args: argparse.Namespace,
    best_epoch: int,
    best_val_accuracy: float,
) -> None:
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feature_cols": feature_cols,
        "selected_feature_payload": selected_payload,
        "seq_len": args.seq_len,
        "num_classes": NUM_CLASSES,
        "state_names": STATE_NAMES,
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
        "sequence_counts": {split: int(len(bundle.labels)) for split, bundle in bundles.items()},
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved %s", metadata_path)


def generate_report(
    report_path: Path,
    feature_cols: list[str],
    selected_payload: dict,
    class_weights: np.ndarray,
    history: list[dict],
    metrics_by_split: dict[str, dict],
    bundles: dict[str, SequenceBundle],
    best_epoch: int,
    model_path: Path,
    metadata_path: Path,
) -> None:
    report: list[str] = []
    report.append("# Trend Regime Training Report\n")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    report.append("## Summary\n")
    report.append(f"- Selected features: {', '.join(feature_cols)}\n")
    report.append("- Sequence length: 60 days\n")
    report.append("- Architecture: LSTM(128) -> MultiHeadAttention(4) -> LSTM(64) -> Dense(32) -> Dense(5)\n")
    report.append(f"- Best epoch: {best_epoch}\n")
    report.append(f"- Saved model: {model_path}\n")
    report.append(f"- Saved metadata: {metadata_path}\n")
    for split_name, bundle in bundles.items():
        report.append(f"- {split_name} sequences: {len(bundle.labels)}\n")
    report.append("\n")

    report.append("## Selected Feature Context\n")
    if "mi_scores" in selected_payload:
        mi_df = (
            pd.Series(selected_payload["mi_scores"], name="mi_score")
            .sort_values(ascending=False)
            .reset_index()
            .rename(columns={"index": "feature"})
        )
        report.append(format_table_block(mi_df))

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

        report.append("Top attended lags:\n")
        report.append(format_table_block(metrics["attention_summary"]))

    report_path.write_text("".join(report), encoding="utf-8")
    logger.info("Saved %s", report_path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    logger.info("=" * 80)
    logger.info("TREND REGIME LSTM TRAINING")
    logger.info("=" * 80)
    logger.info("Device: %s", device)

    model_path = Path(args.model_path)
    metadata_path = Path(args.metadata_path)
    report_path = Path(args.report_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    feature_cols, selected_payload = load_feature_list()
    label_col = "trend_regime_label"

    raw_splits = {split: load_split(split) for split in ["train", "val", "test", "holdout"]}
    for split_name, df in raw_splits.items():
        validate_frame(df, feature_cols, label_col, split_name)

    means, stds = fit_standardizer(raw_splits["train"], feature_cols)
    scaled_splits = {
        split: apply_standardizer(df, feature_cols, means, stds)
        for split, df in raw_splits.items()
    }

    bundles = {
        split: build_sequence_bundle(df, feature_cols, label_col, args.seq_len, split)
        for split, df in scaled_splits.items()
    }

    train_loader = build_loader(bundles["train"], args.batch_size, shuffle=True)
    eval_loaders = {
        split: build_loader(bundle, args.batch_size, shuffle=False)
        for split, bundle in bundles.items()
    }

    class_weights = compute_class_weights(bundles["train"].labels, NUM_CLASSES)
    logger.info("Class weights: %s", {STATE_NAMES[i]: round(float(class_weights[i]), 4) for i in range(NUM_CLASSES)})

    model = TrendRegimeLSTM(input_dim=len(feature_cols)).to(device)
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
        transition_accuracy = compute_transition_accuracy(bundle.labels, eval_result["y_pred"], bundle.tickers)
        attention_summary = summarize_attention(eval_result["attention"])

        metrics_by_split[split_name] = {
            "loss": float(eval_result["loss"]),
            "accuracy": float(eval_result["accuracy"]),
            "transition_accuracy": transition_accuracy,
            "classification_report": class_report_df,
            "confusion_matrix": conf_matrix,
            "attention_summary": attention_summary,
        }

    save_metadata(
        metadata_path=metadata_path,
        feature_cols=feature_cols,
        selected_payload=selected_payload,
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
        class_weights=class_weights,
        history=history,
        metrics_by_split=metrics_by_split,
        bundles=bundles,
        best_epoch=best_epoch,
        model_path=model_path,
        metadata_path=metadata_path,
    )

    logger.info("Best validation accuracy: %.4f at epoch %d", best_val_accuracy, best_epoch)
    logger.info("Test accuracy: %.4f", metrics_by_split["test"]["accuracy"])
    logger.info("Holdout accuracy: %.4f", metrics_by_split["holdout"]["accuracy"])
    logger.info("=" * 80)
    logger.info("TREND REGIME TRAINING COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
