#!/usr/bin/env python3
"""
HMM-based regime label generation script.

Purpose:
    Load engineered feature parquet files, generate volatility/trend/cross
    regime labels, and save labeled outputs under data/features_with_hmm.

Input:
    - data/features/train_features_2020_2022.parquet
    - data/features/val_features_2023.parquet
    - data/features/test_features_2024.parquet
    - data/features/holdout_features_2025.parquet

Output:
    - data/features_with_hmm/train_features_2020_2022.parquet
    - data/features_with_hmm/val_features_2023.parquet
    - data/features_with_hmm/test_features_2024.parquet
    - data/features_with_hmm/holdout_features_2025.parquet
    - data/features_with_hmm/regime_labeling_report.md
    - logs/hmm.log

Usage:
    python scripts/generate_regime_labels.py --config schema/regime_labeling.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from hmmlearn.hmm import GaussianHMM
from sklearn.mixture import GaussianMixture


LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "hmm.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

SPLIT_ORDER = ("train", "val", "test", "holdout")
SPLIT_FILENAMES = {
    "train": "train_features_2020_2022.parquet",
    "val": "val_features_2023.parquet",
    "test": "test_features_2024.parquet",
    "holdout": "holdout_features_2025.parquet",
}

VOL_STATE_NAMES = ["low", "med", "high", "spike"]
TREND_STATE_NAMES = [
    "strong_bear",
    "weak_bear",
    "sideways",
    "weak_bull",
    "strong_bull",
]
CROSS_STATE_NAMES = ["divergent", "neutral", "convergent"]


@dataclass
class HMMDiagnostics:
    name: str
    converged: bool
    iterations: int
    log_likelihood: float
    history: list[float]
    ordered_means: np.ndarray
    ordered_transmat: np.ndarray
    state_names: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate HMM regime labels.")
    parser.add_argument(
        "--config",
        default="schema/regime_labeling.yaml",
        help="Path to regime labeling YAML config relative to project root.",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    config_file = BASE_DIR / config_path
    assert config_file.exists(), f"Config file not found: {config_file}"
    with config_file.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    logger.info("Loaded config from %s", config_file)
    return config


def load_feature_splits(config: dict) -> dict[str, pd.DataFrame]:
    feature_dir = BASE_DIR / config["regime_labeling"]["input"]["features_dir"]
    datasets: dict[str, pd.DataFrame] = {}

    for split in SPLIT_ORDER:
        filename = config["regime_labeling"]["input"]["files"][split]
        path = feature_dir / filename
        assert path.exists(), f"Missing feature file: {path}"
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        datasets[split] = df
        logger.info("Loaded %s: %s rows x %s columns", path.name, len(df), len(df.columns))

    return datasets


def validate_required_columns(datasets: dict[str, pd.DataFrame], required_columns: list[str]) -> None:
    for split, df in datasets.items():
        missing = sorted(set(required_columns) - set(df.columns))
        assert not missing, f"{split}: missing required columns: {missing}"


def compute_forward_returns(df: pd.DataFrame, horizon: int = 30) -> pd.Series:
    ordered = df.sort_values(["ticker", "date"]).copy()
    future_close = ordered.groupby("ticker", sort=False)["close"].shift(-horizon)
    ordered["_forward_30d_return"] = (future_close - ordered["close"]) / ordered["close"]
    return ordered["_forward_30d_return"].sort_index()


def _iter_valid_segments(group: pd.DataFrame, feature_col: str):
    values = group[feature_col].to_numpy(dtype=float)
    indices = group.index.to_numpy()
    valid_mask = np.isfinite(values)
    start = None

    for pos, is_valid in enumerate(valid_mask):
        if is_valid and start is None:
            start = pos
        elif not is_valid and start is not None:
            yield values[start:pos].reshape(-1, 1), indices[start:pos]
            start = None

    if start is not None:
        yield values[start:].reshape(-1, 1), indices[start:]


def extract_hmm_sequences(
    df: pd.DataFrame,
    feature_col: str,
) -> tuple[np.ndarray, list[int], np.ndarray]:
    ordered = df.sort_values(["ticker", "date"])
    sequences = []
    lengths: list[int] = []
    index_chunks = []

    for _, group in ordered.groupby("ticker", sort=False):
        for values, row_indices in _iter_valid_segments(group, feature_col):
            if len(values) == 0:
                continue
            sequences.append(values)
            lengths.append(len(values))
            index_chunks.append(row_indices)

    if not sequences:
        return np.empty((0, 1), dtype=float), [], np.array([], dtype=int)

    return np.vstack(sequences), lengths, np.concatenate(index_chunks)


def build_transition_init(n_states: int, diagonal_persistence: float) -> np.ndarray:
    off_diag = (1.0 - diagonal_persistence) / max(n_states - 1, 1)
    transmat = np.full((n_states, n_states), off_diag, dtype=float)
    np.fill_diagonal(transmat, diagonal_persistence)
    return transmat


def fit_gmm_initialized_hmm(
    X: np.ndarray,
    lengths: list[int],
    n_states: int,
    random_state: int,
    n_iter: int,
    diagonal_persistence: float,
) -> GaussianHMM:
    assert len(X) >= n_states, f"Need at least {n_states} samples to fit HMM"

    gmm = GaussianMixture(
        n_components=n_states,
        covariance_type="full",
        n_init=10,
        random_state=random_state,
    )
    gmm.fit(X)

    order = np.argsort(gmm.means_.reshape(-1))
    initial_means = gmm.means_[order]
    initial_covars = np.array(
        [max(float(np.atleast_2d(gmm.covariances_[idx]).diagonal().mean()), 1e-6) for idx in order]
    ).reshape(-1, 1)
    initial_weights = gmm.weights_[order]
    initial_weights = initial_weights / initial_weights.sum()

    hmm = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=n_iter,
        random_state=random_state,
        min_covar=1e-6,
        init_params="",
        params="stmc",
    )
    hmm.n_features = 1
    hmm.startprob_ = initial_weights
    hmm.transmat_ = build_transition_init(n_states, diagonal_persistence)
    hmm.means_ = initial_means
    hmm.covars_ = initial_covars
    hmm.fit(X, lengths)
    return hmm


def build_hmm_diagnostics(
    name: str,
    model: GaussianHMM,
    X: np.ndarray,
    lengths: list[int],
    state_names: list[str],
) -> HMMDiagnostics:
    order = np.argsort(model.means_.reshape(-1))
    history = [float(x) for x in getattr(model.monitor_, "history", [])]
    return HMMDiagnostics(
        name=name,
        converged=bool(model.monitor_.converged),
        iterations=int(model.monitor_.iter),
        log_likelihood=float(model.score(X, lengths)),
        history=history,
        ordered_means=model.means_.reshape(-1)[order],
        ordered_transmat=model.transmat_[order][:, order],
        state_names=state_names,
    )


def _old_to_new_state_order(model: GaussianHMM) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(model.means_.reshape(-1))
    old_to_new = np.empty(len(order), dtype=int)
    old_to_new[order] = np.arange(len(order))
    return order, old_to_new


def smooth_label_array(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values.astype(float, copy=True)

    output = values.astype(float, copy=True)
    half_window = window // 2

    for idx in range(len(values)):
        start = max(0, idx - half_window)
        end = min(len(values), idx + half_window + 1)
        window_values = values[start:end]
        valid_values = window_values[np.isfinite(window_values)].astype(int)

        if len(valid_values) == 0:
            output[idx] = np.nan
            continue

        unique, counts = np.unique(valid_values, return_counts=True)
        top_count = counts.max()
        candidates = unique[counts == top_count]
        current = values[idx]

        if np.isfinite(current) and int(current) in candidates:
            output[idx] = int(current)
        else:
            output[idx] = int(candidates.min())

    return output


def smooth_labels_by_group(
    df: pd.DataFrame,
    label_col: str,
    window: int,
    group_cols: list[str] | None,
) -> pd.Series:
    smoothed = pd.Series(np.nan, index=df.index, dtype=float)
    sort_cols = (group_cols or []) + ["date"]
    ordered = df.sort_values(sort_cols)

    if group_cols:
        grouped_iter = ordered.groupby(group_cols, sort=False)
    else:
        grouped_iter = [(None, ordered)]

    for _, group in grouped_iter:
        values = group[label_col].to_numpy(dtype=float)
        valid_mask = np.isfinite(values)
        start = None

        for pos, is_valid in enumerate(valid_mask):
            if is_valid and start is None:
                start = pos
            elif not is_valid and start is not None:
                segment = values[start:pos]
                smoothed.loc[group.index[start:pos]] = smooth_label_array(segment, window)
                start = None

        if start is not None:
            segment = values[start:]
            smoothed.loc[group.index[start:]] = smooth_label_array(segment, window)

    return smoothed.astype("Int64")


def apply_hmm_labels(
    df: pd.DataFrame,
    model: GaussianHMM,
    feature_col: str,
    label_col: str,
    prob_cols: list[str],
    smoothing_window: int,
) -> pd.DataFrame:
    out = df.copy()
    order, old_to_new = _old_to_new_state_order(model)

    out[label_col] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    for prob_col in prob_cols:
        out[prob_col] = np.nan

    X, lengths, valid_indices = extract_hmm_sequences(out, feature_col)
    if len(X) == 0:
        return out

    states = model.predict(X, lengths=lengths)
    probs = model.predict_proba(X, lengths=lengths)

    mapped_states = old_to_new[states]
    mapped_probs = probs[:, order]

    out.loc[valid_indices, label_col] = pd.Series(mapped_states, index=valid_indices, dtype="Int64")
    for idx, prob_col in enumerate(prob_cols):
        out.loc[valid_indices, prob_col] = mapped_probs[:, idx]

    out[label_col] = smooth_labels_by_group(out, label_col, smoothing_window, ["ticker"])
    return out


def assign_cross_regime_labels(metric: pd.Series, p25: float, p75: float) -> pd.Series:
    labels = pd.Series(pd.NA, index=metric.index, dtype="Int64")
    valid_mask = metric.notna()
    labels.loc[valid_mask & (metric < p25)] = 0
    labels.loc[valid_mask & (metric > p75)] = 2
    labels.loc[valid_mask & (metric >= p25) & (metric <= p75)] = 1
    return labels


def apply_cross_regime_labels(
    df: pd.DataFrame,
    p25: float,
    p75: float,
    smoothing_window: int,
) -> pd.DataFrame:
    out = df.copy()
    daily = (
        out.sort_values("date")
        .drop_duplicates("date")
        .loc[:, ["date", "average_pairwise_correlation", "pca_pc1_explained_variance"]]
        .copy()
    )
    daily["cross_regime_label"] = assign_cross_regime_labels(daily["average_pairwise_correlation"], p25, p75)
    daily["cross_regime_label"] = smooth_labels_by_group(daily, "cross_regime_label", smoothing_window, None)

    for idx, name in enumerate(CROSS_STATE_NAMES):
        col = f"cross_regime_prob_{name}"
        daily[col] = 0.0
        label_mask = daily["cross_regime_label"] == idx
        daily.loc[label_mask, col] = 1.0
        daily.loc[daily["cross_regime_label"].isna(), col] = np.nan

    return out.merge(
        daily[
            [
                "date",
                "cross_regime_label",
                "cross_regime_prob_divergent",
                "cross_regime_prob_neutral",
                "cross_regime_prob_convergent",
            ]
        ],
        on="date",
        how="left",
        sort=False,
    )


def validate_probability_columns(df: pd.DataFrame, prob_cols: list[str], label_col: str) -> None:
    valid_mask = df[label_col].notna()
    if not valid_mask.any():
        return
    prob_sums = df.loc[valid_mask, prob_cols].sum(axis=1)
    assert np.allclose(prob_sums.to_numpy(dtype=float), 1.0, atol=1e-5), (
        f"{label_col}: probabilities do not sum to 1"
    )


def compute_state_distribution(series: pd.Series, n_states: int) -> pd.Series:
    distribution = series.dropna().astype(int).value_counts(normalize=True).sort_index()
    return distribution.reindex(range(n_states), fill_value=0.0)


def compute_single_day_flip_rate(
    df: pd.DataFrame,
    label_col: str,
    group_cols: list[str] | None,
) -> float:
    total = 0
    flips = 0
    sort_cols = (group_cols or []) + ["date"]
    ordered = df.sort_values(sort_cols)

    if group_cols:
        grouped_iter = ordered.groupby(group_cols, sort=False)
    else:
        grouped_iter = [(None, ordered)]

    for _, group in grouped_iter:
        values = group[label_col].dropna().astype(int).to_numpy()
        if len(values) < 3:
            continue
        total += max(len(values) - 2, 0)
        middle = values[1:-1]
        prev_vals = values[:-2]
        next_vals = values[2:]
        flips += int(np.sum((middle != prev_vals) & (middle != next_vals) & (prev_vals == next_vals)))

    return float(flips / total) if total else 0.0


def format_state_distribution(distribution: pd.Series, state_names: list[str]) -> str:
    lines = []
    for idx, state_name in enumerate(state_names):
        pct = float(distribution.get(idx, 0.0)) * 100
        lines.append(f"- {state_name}: {pct:.2f}%\n")
    return "".join(lines)


def format_table_block(df: pd.DataFrame, float_precision: int = 3) -> str:
    if df.empty:
        return "```text\n(no rows)\n```\n"
    table = df.copy()
    float_cols = table.select_dtypes(include=[np.number]).columns
    for col in float_cols:
        table[col] = table[col].map(lambda x: f"{x:.{float_precision}f}" if pd.notna(x) else "nan")
    return f"```text\n{table.to_string(index=False)}\n```\n"


def extract_example_sequence(
    df: pd.DataFrame,
    label_col: str,
    start_date: str,
    end_date: str,
    ticker: str | None = None,
) -> pd.DataFrame:
    sample = df.copy()
    if ticker is not None and "ticker" in sample.columns:
        sample = sample[sample["ticker"] == ticker]
    sample = sample[(sample["date"] >= start_date) & (sample["date"] <= end_date)]
    if ticker is None and "ticker" in sample.columns:
        sample = sample.drop_duplicates("date")
    keep_cols = ["date"]
    if ticker is not None and "ticker" in sample.columns:
        keep_cols.append("ticker")
    keep_cols.append(label_col)
    sample = sample.loc[:, keep_cols].copy()
    sample["date"] = sample["date"].dt.strftime("%Y-%m-%d")
    return sample.reset_index(drop=True)


def generate_report(
    labeled_splits: dict[str, pd.DataFrame],
    output_dir: Path,
    vol_diag: HMMDiagnostics,
    trend_diag: HMMDiagnostics,
    cross_thresholds: tuple[float, float],
    warnings_list: list[str],
) -> None:
    report: list[str] = []
    report.append("# Regime Labeling Report\n")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    report.append("## Summary\n")
    total_rows = 0
    for split in SPLIT_ORDER:
        df = labeled_splits[split]
        total_rows += len(df)
        report.append(
            f"- {split}: {len(df)} rows, {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}\n"
        )
    report.append(f"- Total rows labeled: {total_rows}\n")
    report.append(
        f"- Vol HMM convergence: {'yes' if vol_diag.converged else 'no'} ({vol_diag.iterations} iterations)\n"
    )
    report.append(
        f"- Trend HMM convergence: {'yes' if trend_diag.converged else 'no'} ({trend_diag.iterations} iterations)\n\n"
    )

    train_df = labeled_splits["train"]
    test_df = labeled_splits["test"]

    report.append("## Vol Regime\n")
    vol_distribution = compute_state_distribution(train_df["vol_regime_label"], len(VOL_STATE_NAMES))
    report.append("State distribution (train):\n")
    report.append(format_state_distribution(vol_distribution, VOL_STATE_NAMES))
    report.append("Mean realized_vol_20d by state (train):\n")
    vol_train = train_df.dropna(subset=["vol_regime_label", "realized_vol_20d"]).copy()
    vol_means = (
        vol_train.groupby(vol_train["vol_regime_label"].astype("Int64"))["realized_vol_20d"]
        .mean()
        .reindex(range(len(VOL_STATE_NAMES)))
        .rename(index=dict(enumerate(VOL_STATE_NAMES)))
        .to_frame("mean_realized_vol_20d")
    )
    report.append(format_table_block(vol_means.reset_index().rename(columns={"index": "state"})))
    report.append("Transition matrix:\n")
    vol_transmat = pd.DataFrame(
        vol_diag.ordered_transmat,
        index=VOL_STATE_NAMES,
        columns=VOL_STATE_NAMES,
    )
    report.append(format_table_block(vol_transmat.reset_index().rename(columns={"index": "state"})))
    report.append("Example BTC regime sequence (2024-01-01 to 2024-01-31):\n")
    report.append(format_table_block(extract_example_sequence(test_df, "vol_regime_label", "2024-01-01", "2024-01-31", ticker="BTC-USDT"), 0))

    report.append("## Trend Regime\n")
    trend_distribution = compute_state_distribution(train_df["trend_regime_label"], len(TREND_STATE_NAMES))
    report.append("State distribution (train):\n")
    report.append(format_state_distribution(trend_distribution, TREND_STATE_NAMES))
    train_forward = train_df.copy()
    train_forward["_forward_30d_return"] = compute_forward_returns(train_forward)
    trend_train = train_forward.dropna(subset=["trend_regime_label", "_forward_30d_return"]).copy()
    trend_means = (
        trend_train.groupby(trend_train["trend_regime_label"].astype("Int64"))["_forward_30d_return"]
        .mean()
        .reindex(range(len(TREND_STATE_NAMES)))
        .rename(index=dict(enumerate(TREND_STATE_NAMES)))
        .to_frame("mean_forward_30d_return")
    )
    report.append("Mean forward_30d_return by state (train):\n")
    report.append(format_table_block(trend_means.reset_index().rename(columns={"index": "state"})))
    report.append("Transition matrix:\n")
    trend_transmat = pd.DataFrame(
        trend_diag.ordered_transmat,
        index=TREND_STATE_NAMES,
        columns=TREND_STATE_NAMES,
    )
    report.append(format_table_block(trend_transmat.reset_index().rename(columns={"index": "state"})))
    report.append("Example BTC regime sequence (2024-01-01 to 2024-01-31):\n")
    report.append(format_table_block(extract_example_sequence(test_df, "trend_regime_label", "2024-01-01", "2024-01-31", ticker="BTC-USDT"), 0))

    report.append("## Cross Regime\n")
    cross_distribution = compute_state_distribution(train_df["cross_regime_label"], len(CROSS_STATE_NAMES))
    report.append("State distribution (train):\n")
    report.append(format_state_distribution(cross_distribution, CROSS_STATE_NAMES))
    report.append(
        f"- Percentile thresholds: p25={cross_thresholds[0]:.4f}, p75={cross_thresholds[1]:.4f}\n"
    )
    cross_train = (
        train_df.dropna(subset=["cross_regime_label", "pca_pc1_explained_variance"])
        .drop_duplicates(["date", "cross_regime_label"])
        .copy()
    )
    pca_validation = (
        cross_train.groupby(cross_train["cross_regime_label"].astype("Int64"))["pca_pc1_explained_variance"]
        .mean()
        .reindex(range(len(CROSS_STATE_NAMES)))
        .rename(index=dict(enumerate(CROSS_STATE_NAMES)))
        .to_frame("mean_pc1_explained_variance")
    )
    report.append("PCA validation by state (train):\n")
    report.append(format_table_block(pca_validation.reset_index().rename(columns={"index": "state"})))
    report.append("Example daily regime sequence (2024-01-01 to 2024-01-31):\n")
    report.append(format_table_block(extract_example_sequence(test_df, "cross_regime_label", "2024-01-01", "2024-01-31"), 0))

    report.append("## Validation Checks\n")
    if warnings_list:
        for warning in warnings_list:
            report.append(f"- WARNING: {warning}\n")
    else:
        report.append("- All configured validation checks passed.\n")

    report_path = output_dir / "regime_labeling_report.md"
    report_path.write_text("".join(report), encoding="utf-8")
    logger.info("Report saved to: %s", report_path)


def collect_validation_warnings(
    labeled_splits: dict[str, pd.DataFrame],
    vol_diag: HMMDiagnostics,
    trend_diag: HMMDiagnostics,
    cross_thresholds: tuple[float, float],
) -> list[str]:
    warnings_list: list[str] = []
    train_df = labeled_splits["train"]

    if not vol_diag.converged:
        warnings_list.append("Volatility HMM did not converge within the configured iteration limit.")
    if not trend_diag.converged:
        warnings_list.append("Trend HMM did not converge within the configured iteration limit.")

    if vol_diag.history and any(curr < prev - 1e-8 for prev, curr in zip(vol_diag.history, vol_diag.history[1:])):
        warnings_list.append("Volatility HMM log-likelihood was not monotonic during training.")
    if trend_diag.history and any(curr < prev - 1e-8 for prev, curr in zip(trend_diag.history, trend_diag.history[1:])):
        warnings_list.append("Trend HMM log-likelihood was not monotonic during training.")

    if np.diag(vol_diag.ordered_transmat).min() < 0.7:
        warnings_list.append("Volatility HMM diagonal persistence fell below 0.70.")
    if np.diag(trend_diag.ordered_transmat).min() < 0.75:
        warnings_list.append("Trend HMM diagonal persistence fell below 0.75.")

    vol_distribution = compute_state_distribution(train_df["vol_regime_label"], len(VOL_STATE_NAMES))
    trend_distribution = compute_state_distribution(train_df["trend_regime_label"], len(TREND_STATE_NAMES))
    cross_distribution = compute_state_distribution(train_df["cross_regime_label"], len(CROSS_STATE_NAMES))

    if float(vol_distribution.max()) > 0.6:
        warnings_list.append("Volatility regime distribution is too concentrated (>60% in one state).")
    if float(trend_distribution.max()) > 0.6:
        warnings_list.append("Trend regime distribution is too concentrated (>60% in one state).")
    if float(cross_distribution.max()) > 0.6:
        warnings_list.append("Cross regime distribution is too concentrated (>60% in one state).")

    if vol_diag.ordered_means[0] >= vol_diag.ordered_means[-1]:
        warnings_list.append("Volatility regime means were not separated after ordering.")
    if trend_diag.ordered_means[-1] <= 0:
        warnings_list.append("Strong bull trend state mean forward return is not positive.")
    if abs(trend_diag.ordered_means[2]) > 0.03:
        warnings_list.append("Sideways trend state mean forward return is not centered near zero.")

    cross_daily = (
        train_df.dropna(subset=["cross_regime_label"])
        .drop_duplicates("date")
        .loc[:, ["cross_regime_label", "pca_pc1_explained_variance"]]
    )
    if cross_daily["pca_pc1_explained_variance"].dropna().empty:
        warnings_list.append("Cross-regime PCA validation is unavailable because pca_pc1_explained_variance is all NaN.")
        convergent_pc1 = np.nan
        divergent_pc1 = np.nan
    else:
        convergent_pc1 = cross_daily.loc[
            cross_daily["cross_regime_label"] == 2, "pca_pc1_explained_variance"
        ].mean()
        divergent_pc1 = cross_daily.loc[
            cross_daily["cross_regime_label"] == 0, "pca_pc1_explained_variance"
        ].mean()
    if pd.notna(convergent_pc1) and convergent_pc1 < 0.7:
        warnings_list.append("Convergent cross regime PC1 explained variance is below 0.70.")
    if pd.notna(divergent_pc1) and divergent_pc1 > 0.5:
        warnings_list.append("Divergent cross regime PC1 explained variance is above 0.50.")

    vol_flip_rate = compute_single_day_flip_rate(train_df, "vol_regime_label", ["ticker"])
    trend_flip_rate = compute_single_day_flip_rate(train_df, "trend_regime_label", ["ticker"])
    cross_flip_rate = compute_single_day_flip_rate(
        train_df.drop_duplicates("date"), "cross_regime_label", None
    )
    if vol_flip_rate > 0.05:
        warnings_list.append(f"Volatility single-day flip rate is high ({vol_flip_rate:.2%}).")
    if trend_flip_rate > 0.05:
        warnings_list.append(f"Trend single-day flip rate is high ({trend_flip_rate:.2%}).")
    if cross_flip_rate > 0.05:
        warnings_list.append(f"Cross-regime single-day flip rate is high ({cross_flip_rate:.2%}).")

    if cross_thresholds[0] >= cross_thresholds[1]:
        warnings_list.append("Cross-regime thresholds are invalid (p25 >= p75).")

    return warnings_list


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    datasets = load_feature_splits(config)
    validate_required_columns(
        datasets,
        config["regime_labeling"]["input"]["required_columns"],
    )

    output_dir = BASE_DIR / "data" / "features_with_hmm"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", output_dir)

    labeled_splits = {split: df.copy() for split, df in datasets.items()}

    logger.info("Step 1/3: volatility regime HMM")
    vol_feature = config["vol_regime_hmm"]["input_feature"]
    vol_cfg = config["vol_regime_hmm"]["hmm_config"]["hyperparameters"]
    vol_X, vol_lengths, _ = extract_hmm_sequences(datasets["train"], vol_feature)
    vol_hmm = fit_gmm_initialized_hmm(
        X=vol_X,
        lengths=vol_lengths,
        n_states=config["vol_regime_hmm"]["states"]["n_states"],
        random_state=vol_cfg["random_state"],
        n_iter=vol_cfg["n_iter"],
        diagonal_persistence=0.85,
    )
    vol_diag = build_hmm_diagnostics("vol_regime", vol_hmm, vol_X, vol_lengths, VOL_STATE_NAMES)
    for split in SPLIT_ORDER:
        labeled_splits[split] = apply_hmm_labels(
            labeled_splits[split],
            vol_hmm,
            feature_col=vol_feature,
            label_col="vol_regime_label",
            prob_cols=[
                "vol_regime_prob_low",
                "vol_regime_prob_med",
                "vol_regime_prob_high",
                "vol_regime_prob_spike",
            ],
            smoothing_window=3,
        )
        validate_probability_columns(
            labeled_splits[split],
            [
                "vol_regime_prob_low",
                "vol_regime_prob_med",
                "vol_regime_prob_high",
                "vol_regime_prob_spike",
            ],
            "vol_regime_label",
        )

    logger.info("Step 2/3: trend regime HMM")
    trend_cfg = config["trend_regime_hmm"]["hmm_config"]["hyperparameters"]
    trend_train = datasets["train"].copy()
    trend_train["_forward_30d_return"] = compute_forward_returns(trend_train)
    trend_X, trend_lengths, _ = extract_hmm_sequences(trend_train, "_forward_30d_return")
    trend_hmm = fit_gmm_initialized_hmm(
        X=trend_X,
        lengths=trend_lengths,
        n_states=config["trend_regime_hmm"]["states"]["n_states"],
        random_state=trend_cfg["random_state"],
        n_iter=trend_cfg["n_iter"],
        diagonal_persistence=0.90,
    )
    trend_diag = build_hmm_diagnostics("trend_regime", trend_hmm, trend_X, trend_lengths, TREND_STATE_NAMES)
    for split in SPLIT_ORDER:
        working = labeled_splits[split].copy()
        working["_forward_30d_return"] = compute_forward_returns(working)
        working = apply_hmm_labels(
            working,
            trend_hmm,
            feature_col="_forward_30d_return",
            label_col="trend_regime_label",
            prob_cols=[
                "trend_regime_prob_strong_bear",
                "trend_regime_prob_weak_bear",
                "trend_regime_prob_sideways",
                "trend_regime_prob_weak_bull",
                "trend_regime_prob_strong_bull",
            ],
            smoothing_window=7,
        )
        working = working.drop(columns=["_forward_30d_return"])
        labeled_splits[split] = working
        validate_probability_columns(
            labeled_splits[split],
            [
                "trend_regime_prob_strong_bear",
                "trend_regime_prob_weak_bear",
                "trend_regime_prob_sideways",
                "trend_regime_prob_weak_bull",
                "trend_regime_prob_strong_bull",
            ],
            "trend_regime_label",
        )

    logger.info("Step 3/3: cross-sectional regime labels")
    cross_train_daily = (
        datasets["train"]
        .sort_values("date")
        .drop_duplicates("date")
        .loc[:, ["date", "average_pairwise_correlation"]]
    )
    cross_p25, cross_p75 = np.nanpercentile(
        cross_train_daily["average_pairwise_correlation"].to_numpy(dtype=float),
        [25, 75],
    )
    for split in SPLIT_ORDER:
        labeled_splits[split] = apply_cross_regime_labels(
            labeled_splits[split],
            p25=float(cross_p25),
            p75=float(cross_p75),
            smoothing_window=5,
        )
        validate_probability_columns(
            labeled_splits[split],
            [
                "cross_regime_prob_divergent",
                "cross_regime_prob_neutral",
                "cross_regime_prob_convergent",
            ],
            "cross_regime_label",
        )

    expected_new_columns = [
        "vol_regime_label",
        "vol_regime_prob_low",
        "vol_regime_prob_med",
        "vol_regime_prob_high",
        "vol_regime_prob_spike",
        "trend_regime_label",
        "trend_regime_prob_strong_bear",
        "trend_regime_prob_weak_bear",
        "trend_regime_prob_sideways",
        "trend_regime_prob_weak_bull",
        "trend_regime_prob_strong_bull",
        "cross_regime_label",
        "cross_regime_prob_divergent",
        "cross_regime_prob_neutral",
        "cross_regime_prob_convergent",
    ]

    for split in SPLIT_ORDER:
        missing_cols = sorted(set(expected_new_columns) - set(labeled_splits[split].columns))
        assert not missing_cols, f"{split}: missing output columns: {missing_cols}"

    warnings_list = collect_validation_warnings(
        labeled_splits=labeled_splits,
        vol_diag=vol_diag,
        trend_diag=trend_diag,
        cross_thresholds=(float(cross_p25), float(cross_p75)),
    )

    for split in SPLIT_ORDER:
        output_path = output_dir / SPLIT_FILENAMES[split]
        labeled_splits[split].to_parquet(output_path, index=False)
        logger.info("Saved %s", output_path)

    generate_report(
        labeled_splits=labeled_splits,
        output_dir=output_dir,
        vol_diag=vol_diag,
        trend_diag=trend_diag,
        cross_thresholds=(float(cross_p25), float(cross_p75)),
        warnings_list=warnings_list,
    )

    logger.info("Regime labeling complete")
    if warnings_list:
        logger.warning("Validation warnings: %s", warnings_list)


if __name__ == "__main__":
    main()
