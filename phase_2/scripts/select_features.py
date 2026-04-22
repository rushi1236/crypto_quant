#!/usr/bin/env python3
"""
Feature selection script.

Purpose:
    Remove redundant features and select the final feature sets for the
    volatility, trend, and cross-sectional regime models.

Input:
    - data/features_with_hmm/train_features_2020_2022.parquet

Output:
    - data/features_with_hmm/selected_features_vol.json
    - data/features_with_hmm/selected_features_trend.json
    - data/features_with_hmm/selected_features_cross.json
    - data/features_with_hmm/feature_selection_report.md
    - logs/feature_selection.log

Methods:
    1. Correlation pruning (drop redundant features with abs(corr) > 0.90)
    2. Mutual information ranking for vol/trend targets
    3. Keep top K features per model family

Usage:
    python scripts/select_features.py
"""

from __future__ import annotations

import json
import logging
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

from sklearn.feature_selection import mutual_info_classif


LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "feature_selection.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

INPUT_PATH = BASE_DIR / "data" / "features_with_hmm" / "train_features_2020_2022.parquet"
OUTPUT_DIR = BASE_DIR / "data" / "features_with_hmm"
CORR_THRESHOLD = 0.90
MI_THRESHOLD = 0.05
RANDOM_STATE = 42

VOL_CANDIDATES = [
    "realized_vol_5d",
    "realized_vol_10d",
    "realized_vol_20d",
    "realized_vol_60d",
    "atr_values",
    "parkinson_vol",
    "garman_klass_vol",
    "vol_of_vol_5",
    "vol_of_vol_10",
    "vol_of_vol_20",
    "vol_of_vol_60",
    "volume_volatility_5",
    "volume_volatility_10",
    "volume_volatility_20",
    "volume_volatility_60",
    "returns_squared",
    "realized_vol_20d_lag1",
    "realized_vol_20d_lag5",
    "return_skewness_30d",
    "return_kurtosis_30d",
    "bb_width",
]

TREND_CANDIDATES = [
    "momentum_20d",
    "momentum_50d",
    "close_normalized",
    "linear_regression_slope",
    "rate_of_change",
    "momentum_20d_lag1",
    "volume_normalized",
    "volume_change",
    "return_skewness_30d",
]

CROSS_CANDIDATES = [
    "rolling_correlation_to_btc_30d",
    "rolling_beta_to_btc_60d",
    "correlation_change_7d",
    "pca_pc1_explained_variance",
    "average_pairwise_correlation",
]


@dataclass
class SelectionResult:
    name: str
    target_col: str | None
    selected_features: list[str]
    usable_candidates: list[str]
    excluded_candidates: dict[str, str]
    dropped_correlated: list[dict]
    mi_scores: pd.Series
    corr_matrix: pd.DataFrame
    selection_method: str
    note: str | None = None


def load_training_frame() -> pd.DataFrame:
    assert INPUT_PATH.exists(), f"Missing labeled training file: {INPUT_PATH}"
    df = pd.read_parquet(INPUT_PATH)
    df["date"] = pd.to_datetime(df["date"])
    logger.info("Loaded %s: %s rows x %s columns", INPUT_PATH.name, len(df), len(df.columns))
    return df


def usable_candidate_features(df: pd.DataFrame, candidates: list[str]) -> tuple[list[str], dict[str, str]]:
    usable: list[str] = []
    excluded: dict[str, str] = {}

    for feature in candidates:
        if feature not in df.columns:
            excluded[feature] = "missing_column"
            continue
        series = pd.to_numeric(df[feature], errors="coerce")
        if series.notna().sum() == 0:
            excluded[feature] = "all_nan"
            continue
        if float(series.nunique(dropna=True)) <= 1:
            excluded[feature] = "constant"
            continue
        usable.append(feature)

    return usable, excluded


def build_analysis_frame(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> pd.DataFrame:
    assert target_col in df.columns, f"Missing target column: {target_col}"
    analysis = df.loc[df[target_col].notna(), feature_cols + [target_col]].copy()
    assert len(analysis) > 0, f"No rows with non-null target for {target_col}"
    for feature in feature_cols:
        analysis[feature] = pd.to_numeric(analysis[feature], errors="coerce")
        median_value = analysis[feature].median(skipna=True)
        if pd.isna(median_value):
            median_value = 0.0
        analysis[feature] = analysis[feature].fillna(median_value)
    analysis[target_col] = analysis[target_col].astype(int)
    return analysis


def compute_mi_scores(analysis_df: pd.DataFrame, feature_cols: list[str], target_col: str) -> pd.Series:
    X = analysis_df[feature_cols]
    y = analysis_df[target_col]
    scores = mutual_info_classif(X, y, random_state=RANDOM_STATE)
    mi_scores = pd.Series(scores, index=feature_cols).sort_values(ascending=False)
    return mi_scores


def prune_correlated_features(
    analysis_df: pd.DataFrame,
    ordered_features: list[str],
    threshold: float,
) -> tuple[list[str], list[dict], pd.DataFrame]:
    corr_matrix = analysis_df[ordered_features].corr().abs()
    kept: list[str] = []
    dropped: list[dict] = []

    for feature in ordered_features:
        correlated_with = [
            kept_feature
            for kept_feature in kept
            if pd.notna(corr_matrix.loc[feature, kept_feature]) and corr_matrix.loc[feature, kept_feature] > threshold
        ]
        if correlated_with:
            strongest = max(correlated_with, key=lambda name: float(corr_matrix.loc[feature, name]))
            dropped.append(
                {
                    "dropped_feature": feature,
                    "kept_feature": strongest,
                    "correlation": float(corr_matrix.loc[feature, strongest]),
                }
            )
            continue
        kept.append(feature)

    return kept, dropped, corr_matrix


def finalize_top_features(
    ranked_features: list[str],
    mi_scores: pd.Series,
    top_k: int,
    threshold: float,
) -> list[str]:
    above_threshold = [feature for feature in ranked_features if float(mi_scores[feature]) >= threshold]
    if len(above_threshold) >= top_k:
        return above_threshold[:top_k]
    return ranked_features[:top_k]


def select_supervised_feature_set(
    df: pd.DataFrame,
    name: str,
    target_col: str,
    candidates: list[str],
    top_k: int,
) -> SelectionResult:
    usable_candidates, excluded_candidates = usable_candidate_features(df, candidates)
    assert usable_candidates, f"{name}: no usable candidate features"

    analysis_df = build_analysis_frame(df, usable_candidates, target_col)
    mi_scores = compute_mi_scores(analysis_df, usable_candidates, target_col)
    ranked_features = mi_scores.index.tolist()
    pruned_features, dropped_correlated, corr_matrix = prune_correlated_features(
        analysis_df,
        ranked_features,
        CORR_THRESHOLD,
    )
    selected_features = finalize_top_features(pruned_features, mi_scores, top_k, MI_THRESHOLD)

    assert len(selected_features) == top_k, (
        f"{name}: expected {top_k} selected features, found {len(selected_features)}"
    )

    logger.info(
        "%s selection complete: %s candidates, %s selected",
        name,
        len(usable_candidates),
        len(selected_features),
    )

    return SelectionResult(
        name=name,
        target_col=target_col,
        selected_features=selected_features,
        usable_candidates=usable_candidates,
        excluded_candidates=excluded_candidates,
        dropped_correlated=dropped_correlated,
        mi_scores=mi_scores,
        corr_matrix=corr_matrix.loc[selected_features, selected_features],
        selection_method=f"mutual_information + correlation_threshold_{CORR_THRESHOLD}",
    )


def select_cross_feature_set(df: pd.DataFrame) -> SelectionResult:
    usable_candidates, excluded_candidates = usable_candidate_features(df, CROSS_CANDIDATES)
    assert usable_candidates, "cross: no usable candidate features"
    selected_features = usable_candidates.copy()

    logger.info(
        "cross selection complete: %s usable features retained",
        len(selected_features),
    )

    return SelectionResult(
        name="cross",
        target_col=None,
        selected_features=selected_features,
        usable_candidates=usable_candidates,
        excluded_candidates=excluded_candidates,
        dropped_correlated=[],
        mi_scores=pd.Series(dtype=float),
        corr_matrix=df[selected_features].corr().abs(),
        selection_method="use_all_cross_asset_features",
        note="Cross-sectional features define the regime, no selection needed",
    )


def write_selection_json(result: SelectionResult, output_path: Path) -> None:
    payload = {
        "features": result.selected_features,
        "selection_method": result.selection_method,
        "num_candidates": len(result.usable_candidates),
    }

    if not result.mi_scores.empty:
        payload["mi_scores"] = {
            feature: float(result.mi_scores[feature])
            for feature in result.selected_features
        }
    if result.note:
        payload["note"] = result.note

    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved %s", output_path)


def format_table_block(df: pd.DataFrame, float_precision: int = 4) -> str:
    if df.empty:
        return "```text\n(no rows)\n```\n"
    table = df.copy()
    float_cols = table.select_dtypes(include=[np.number]).columns
    for col in float_cols:
        table[col] = table[col].map(lambda x: f"{x:.{float_precision}f}" if pd.notna(x) else "nan")
    return f"```text\n{table.to_string(index=False)}\n```\n"


def format_exclusions(excluded: dict[str, str]) -> str:
    if not excluded:
        return "- None\n"
    lines = []
    for feature, reason in sorted(excluded.items()):
        lines.append(f"- {feature}: {reason}\n")
    return "".join(lines)


def format_dropped_correlations(dropped_correlated: list[dict]) -> str:
    if not dropped_correlated:
        return "- None\n"
    rows = pd.DataFrame(dropped_correlated)
    return format_table_block(rows)


def generate_report(results: list[SelectionResult], output_path: Path) -> None:
    report: list[str] = []
    report.append("# Feature Selection Report\n")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    report.append("## Summary\n")
    for result in results:
        report.append(
            f"- {result.name}: {len(result.selected_features)} selected from {len(result.usable_candidates)} usable candidates\n"
        )
    report.append("\n")

    for result in results:
        report.append(f"## {result.name.title()} Features\n")
        report.append(f"- Selection method: {result.selection_method}\n")
        if result.target_col:
            report.append(f"- Target column: {result.target_col}\n")
        if result.note:
            report.append(f"- Note: {result.note}\n")
        report.append(f"- Selected features: {', '.join(result.selected_features)}\n\n")

        report.append("Excluded candidates:\n")
        report.append(format_exclusions(result.excluded_candidates))
        report.append("\n")

        if not result.mi_scores.empty:
            mi_table = result.mi_scores.rename("mi_score").reset_index().rename(columns={"index": "feature"})
            report.append("Mutual information ranking:\n")
            report.append(format_table_block(mi_table))

        report.append("Dropped due to correlation threshold:\n")
        report.append(format_dropped_correlations(result.dropped_correlated))
        report.append("\nSelected-feature correlation matrix:\n")
        report.append(format_table_block(result.corr_matrix.reset_index().rename(columns={"index": "feature"})))
        report.append("\n")

    output_path.write_text("".join(report), encoding="utf-8")
    logger.info("Saved %s", output_path)


def main() -> None:
    logger.info("=" * 80)
    logger.info("FEATURE SELECTION")
    logger.info("=" * 80)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_training_frame()

    required_targets = ["vol_regime_label", "trend_regime_label", "cross_regime_label"]
    missing_targets = sorted(set(required_targets) - set(train_df.columns))
    assert not missing_targets, f"Missing regime targets in training data: {missing_targets}"

    vol_result = select_supervised_feature_set(
        train_df,
        name="vol",
        target_col="vol_regime_label",
        candidates=VOL_CANDIDATES,
        top_k=5,
    )
    trend_result = select_supervised_feature_set(
        train_df,
        name="trend",
        target_col="trend_regime_label",
        candidates=TREND_CANDIDATES,
        top_k=4,
    )
    cross_result = select_cross_feature_set(train_df)

    write_selection_json(vol_result, OUTPUT_DIR / "selected_features_vol.json")
    write_selection_json(trend_result, OUTPUT_DIR / "selected_features_trend.json")
    write_selection_json(cross_result, OUTPUT_DIR / "selected_features_cross.json")
    generate_report(
        [vol_result, trend_result, cross_result],
        OUTPUT_DIR / "feature_selection_report.md",
    )

    logger.info("=" * 80)
    logger.info("FEATURE SELECTION COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
