#!/usr/bin/env python3
"""
PPO Agent Training v2 - Anti-Overfitting Edition
=================================================

Key improvements:
1. RegimeAttentionExtractor: learns to downweight noisy trend signals
2. Improved reward function: penalizes turnover, drawdown, concentration, and volatility
3. ValidationCallback: checkpointing and early stopping on validation Sortino
4. Conservative hyperparameters: lower LR, tighter clipping, larger rollout windows
5. Observation normalization: context slice normalized with running statistics
6. Production logging/reporting: metadata, markdown report, baselines, and checkpoints

Notes:
    - `schema/ppo_meta_model.yaml` is used as a reference only.
    - Regime probabilities remain in raw probability space so the attention
      extractor can reason over them directly.
    - Only market + portfolio context features are normalized online.

Usage:
    python scripts/train_ppo_agent.py --total-timesteps 1000000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn


LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "ppo_agent.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

VOL_STATE_NAMES = ["low_vol", "med_vol", "high_vol", "spike"]
TREND_STATE_NAMES = ["strong_bear", "weak_bear", "sideways", "weak_bull", "strong_bull"]
CROSS_STATE_NAMES = ["divergent", "neutral", "convergent"]
MARKET_FEATURE_NAMES = [
    "btc_dollar_volume_share",
    "market_return_7d",
    "market_volume_change_7d",
    "market_realized_vol_20d",
    "days_since_last_regime_change",
]
PORTFOLIO_FEATURE_NAMES = [
    "current_cash_pct",
    "current_drawdown_from_peak",
    "days_in_current_positions",
]
REGIME_DIM = len(VOL_STATE_NAMES) + len(TREND_STATE_NAMES) + len(CROSS_STATE_NAMES)
CONTEXT_DIM = len(MARKET_FEATURE_NAMES) + len(PORTFOLIO_FEATURE_NAMES)
STATE_DIM = REGIME_DIM + CONTEXT_DIM

INITIAL_CAPITAL = 10_000.0
TRANSACTION_COST = 0.0015
MAX_CAPITAL_ALLOCATION = 0.90
MAX_POSITION_SIZE = 0.30
OBS_CONTEXT_SLICE = slice(REGIME_DIM, STATE_DIM)
SPLIT_FILE_NAMES = {
    "train": "train_features_2020_2022.parquet",
    "val": "val_features_2023.parquet",
    "test": "test_features_2024.parquet",
    "holdout": "holdout_features_2025.parquet",
}


@dataclass
class ModelMetadata:
    feature_cols: list[str]
    means: dict[str, float]
    stds: dict[str, float]
    seq_len: int | None
    ticker_universe: list[str] | None
    edge_threshold: float | None


@dataclass
class WeeklyStateBundle:
    split_name: str
    dates: list[str]
    fixed_states: np.ndarray
    asset_returns: np.ndarray
    availability: np.ndarray
    dominant_cross: np.ndarray
    dominant_vol: np.ndarray
    dominant_trend: np.ndarray
    tickers: list[str]


@dataclass
class RolloutResult:
    metrics: dict[str, float]
    steps: pd.DataFrame


class ScaledDotProductAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_dim))
        self.scale = hidden_dim ** -0.5

    def forward(self, sequence_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.matmul(sequence_output, self.query) * self.scale
        weights = torch.softmax(scores, dim=1)
        attended = sequence_output * weights.unsqueeze(-1)
        return attended, weights


class VolRegimeLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim_1: int = 64, hidden_dim_2: int = 32):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_dim_1, batch_first=True)
        self.sequence_dropout = nn.Dropout(0.2)
        self.attention = ScaledDotProductAttention(hidden_dim_1)
        self.lstm2 = nn.LSTM(hidden_dim_1, hidden_dim_2, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim_2, 16)
        self.fc_dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(16, len(VOL_STATE_NAMES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, _ = self.lstm1(x)
        x = self.sequence_dropout(x)
        x, attention_weights = self.attention(x)
        x, _ = self.lstm2(x)
        x = self.sequence_dropout(x)
        last_hidden = x[:, -1, :]
        x = torch.relu(self.fc1(last_hidden))
        x = self.fc_dropout(x)
        logits = self.fc2(x)
        return logits, attention_weights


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
        self.fc2 = nn.Linear(32, len(TREND_STATE_NAMES))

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
        self.fc2 = nn.Linear(32, len(CROSS_STATE_NAMES))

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


class RegimeAttentionExtractor(BaseFeaturesExtractor):
    """
    Feature extractor that keeps regime probabilities in raw probability space,
    applies learned attention with a reliability prior, and processes context
    features separately.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)

        reliability_prior = torch.tensor(
            [0.98, 0.98, 0.98, 0.98] + [0.33] * 5 + [0.85, 0.85, 0.85],
            dtype=torch.float32,
        )
        self.register_buffer("reliability_log_prior", torch.log(reliability_prior + 1e-6))

        self.regime_attention_logits = nn.Sequential(
            nn.Linear(REGIME_DIM, 24),
            nn.ReLU(),
            nn.Linear(24, REGIME_DIM),
        )
        self.regime_processor = nn.Sequential(
            nn.Linear(REGIME_DIM, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.context_processor = nn.Sequential(
            nn.Linear(CONTEXT_DIM, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.combiner = nn.Sequential(
            nn.Linear(128, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        regime_probs = observations[:, :REGIME_DIM]
        context_feats = observations[:, REGIME_DIM:]

        attention_logits = self.regime_attention_logits(regime_probs)
        attention_weights = torch.softmax(attention_logits + self.reliability_log_prior.unsqueeze(0), dim=-1)
        attended_regimes = regime_probs * attention_weights

        regime_features = self.regime_processor(attended_regimes)
        context_features = self.context_processor(context_feats)
        combined = torch.cat([regime_features, context_features], dim=1)
        return self.combiner(combined)


class ObservationNormalizer(gym.ObservationWrapper):
    """
    Normalize only the market + portfolio context slice.

    Regime probabilities remain unnormalized so the attention extractor can
    operate on meaningful probability inputs.
    """

    def __init__(
        self,
        env: gym.Env,
        shared_obs_rms: RunningMeanStd | None = None,
        update_stats: bool = True,
    ):
        super().__init__(env)
        self.obs_rms = shared_obs_rms if shared_obs_rms is not None else RunningMeanStd(shape=(CONTEXT_DIM,))
        self.update_stats = update_stats
        self.epsilon = 1e-8
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=env.observation_space.shape, dtype=np.float32)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32).copy()
        context = obs[OBS_CONTEXT_SLICE]
        if self.update_stats:
            self.obs_rms.update(context[None, :])
        normalized = (context - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon)
        obs[OBS_CONTEXT_SLICE] = np.clip(normalized, -10.0, 10.0).astype(np.float32)
        return obs.astype(np.float32)


class RegimeAwarePortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, bundle: WeeklyStateBundle, seed: int = 42):
        super().__init__()
        self.bundle = bundle
        self.initial_capital = INITIAL_CAPITAL
        self.transaction_cost = TRANSACTION_COST
        self.max_capital_allocation = MAX_CAPITAL_ALLOCATION
        self.max_position_size = MAX_POSITION_SIZE
        self.num_assets = len(bundle.tickers)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(STATE_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1 + self.num_assets,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_idx = 0
        self.portfolio_value = self.initial_capital
        self.prev_value = self.initial_capital
        self.peak_value = self.initial_capital
        self.current_exposures = np.zeros(self.num_assets, dtype=np.float32)
        self.weekly_returns: list[float] = []
        self.turnovers: list[float] = []
        self.exposures: list[float] = []
        self.concentrations: list[float] = []
        self.cash_history: list[float] = []
        self.current_drawdowns: list[float] = []
        self.days_in_current_positions = 0.0
        return self._get_observation(), {"date": self.bundle.dates[self.step_idx]}

    @property
    def current_drawdown(self) -> float:
        return max(0.0, 1.0 - (self.portfolio_value / self.peak_value))

    def _get_observation(self) -> np.ndarray:
        fixed_state = self.bundle.fixed_states[self.step_idx]
        exposure = float(self.current_exposures.sum())
        cash_pct = 1.0 - exposure
        portfolio_state = np.asarray(
            [
                cash_pct,
                self.current_drawdown,
                min(self.days_in_current_positions / 52.0, 1.0),
            ],
            dtype=np.float32,
        )
        observation = np.concatenate([fixed_state, portfolio_state]).astype(np.float32)
        assert observation.shape == (STATE_DIM,), f"Expected state dim {STATE_DIM}, found {observation.shape}"
        return observation

    def _process_action(self, action: np.ndarray, availability: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        availability_bool = availability.astype(bool)
        if not availability_bool.any():
            return 0.0, np.zeros(self.num_assets, dtype=np.float32), np.zeros(self.num_assets, dtype=np.float32)

        capital_allocation = float(np.clip((float(action[0]) + 1.0) * 0.5 * self.max_capital_allocation, 0.0, self.max_capital_allocation))
        raw_logits = np.asarray(action[1:], dtype=np.float64)
        masked_logits = raw_logits.copy()
        masked_logits[~availability_bool] = -1e9
        stable_logits = masked_logits - masked_logits[availability_bool].max()
        exp_logits = np.zeros_like(stable_logits)
        exp_logits[availability_bool] = np.exp(stable_logits[availability_bool])
        weights = exp_logits / exp_logits.sum()
        weights = enforce_weight_cap(weights, availability_bool, self.max_position_size)
        exposures = (capital_allocation * weights).astype(np.float32)
        return capital_allocation, weights.astype(np.float32), exposures

    def calculate_reward(self, weekly_return: float, turnover: float, concentration: float) -> float:
        if len(self.weekly_returns) >= 4:
            returns = np.asarray(self.weekly_returns[-4:], dtype=np.float64)
            negative_returns = returns[returns < 0]
            if len(negative_returns) > 0:
                downside_std = float(np.std(negative_returns)) + 1e-8
                sortino = float(np.mean(returns) / downside_std)
            else:
                sortino = float(np.mean(returns) / 0.01)
        else:
            sortino = float(weekly_return / 0.01)

        sortino_scaled = float(np.clip(sortino, -5.0, 5.0))
        turnover_penalty = -0.002 * turnover
        drawdown_penalty = -1.0 if self.current_drawdown > 0.15 else 0.0
        concentration_penalty = -0.5 if concentration > 0.30 else 0.0

        if len(self.weekly_returns) >= 4:
            returns_vol = float(np.std(self.weekly_returns[-4:]))
            volatility_penalty = -0.1 * returns_vol if returns_vol > 0.15 else 0.0
        else:
            volatility_penalty = 0.0

        reward = sortino_scaled + turnover_penalty + drawdown_penalty + concentration_penalty + volatility_penalty
        return float(np.clip(reward, -10.0, 10.0))

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        current_idx = self.step_idx
        current_returns = self.bundle.asset_returns[current_idx]
        availability = self.bundle.availability[current_idx]

        self.prev_value = self.portfolio_value
        capital_allocation, weights, target_exposures = self._process_action(action, availability)
        turnover = float(np.abs(target_exposures - self.current_exposures).sum())
        gross_return = float(np.dot(target_exposures, current_returns))
        weekly_return = gross_return - (self.transaction_cost * turnover)

        self.portfolio_value *= 1.0 + weekly_return
        self.peak_value = max(self.peak_value, self.portfolio_value)
        concentration = float(np.square(weights[availability.astype(bool)]).sum()) if capital_allocation > 0 else 0.0

        if capital_allocation <= 1e-6:
            self.days_in_current_positions = 0.0
        elif turnover < 1e-4:
            self.days_in_current_positions += 7.0
        else:
            self.days_in_current_positions = 7.0

        self.current_exposures = target_exposures
        self.weekly_returns.append(weekly_return)
        self.turnovers.append(turnover)
        self.exposures.append(float(target_exposures.sum()))
        self.concentrations.append(concentration)
        self.cash_history.append(1.0 - float(target_exposures.sum()))
        self.current_drawdowns.append(self.current_drawdown)

        reward = self.calculate_reward(weekly_return, turnover, concentration)

        terminated = bool(self.current_drawdown > 0.30 or self.portfolio_value < 0.50 * self.initial_capital)
        self.step_idx += 1
        truncated = self.step_idx >= len(self.bundle.fixed_states)

        info = {
            "date": self.bundle.dates[current_idx],
            "weekly_return": weekly_return,
            "gross_return": gross_return,
            "turnover": turnover,
            "portfolio_value": self.portfolio_value,
            "current_drawdown": self.current_drawdown,
            "drawdown": -self.current_drawdown,
            "capital_allocation": capital_allocation,
            "concentration": concentration,
            "cash_pct": 1.0 - float(target_exposures.sum()),
        }

        if terminated or truncated:
            info["episode_metrics"] = compute_episode_metrics(
                weekly_returns=self.weekly_returns,
                turnovers=self.turnovers,
                exposures=self.exposures,
                concentrations=self.concentrations,
                cash_history=self.cash_history,
                current_drawdowns=self.current_drawdowns,
                initial_capital=self.initial_capital,
                final_value=self.portfolio_value,
            )

        next_observation = np.zeros(STATE_DIM, dtype=np.float32) if (terminated or truncated) else self._get_observation()
        return next_observation, reward, terminated, truncated, info


class ValidationCallback(BaseCallback):
    """
    Evaluate the PPO agent on a held-out validation environment and stop early
    when validation Sortino stops improving.
    """

    def __init__(
        self,
        val_env: gym.Env,
        best_model_path: Path,
        check_freq: int = 10_000,
        patience: int | None = None,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.val_env = val_env
        self.best_model_path = best_model_path
        self.check_freq = check_freq
        self.patience = patience
        self.best_val_sortino = -np.inf
        self.best_step = 0
        self.patience_counter = 0
        self.evaluations: list[dict[str, float | int | bool]] = []

    def evaluate_validation(self) -> dict[str, float]:
        result = rollout_policy(self.model, self.val_env, deterministic=True)
        return {
            "sortino": float(result.metrics["sortino_ratio"]),
            "return": float(result.metrics["total_return"]),
            "max_drawdown": float(result.metrics["max_drawdown"]),
            "win_rate": float(result.metrics["win_rate"]),
        }

    def _on_step(self) -> bool:
        if self.num_timesteps == 0 or self.num_timesteps % self.check_freq != 0:
            return True

        val_metrics = self.evaluate_validation()
        val_sortino = val_metrics["sortino"]
        improved = val_sortino > self.best_val_sortino + 1e-9

        self.logger.record("val/sortino", val_sortino)
        self.logger.record("val/return", val_metrics["return"])
        self.logger.record("val/max_drawdown", val_metrics["max_drawdown"])
        self.logger.record("val/win_rate", val_metrics["win_rate"])
        self.logger.record("val/is_best", float(improved))
        self.logger.dump(step=self.num_timesteps)

        row = {
            "timesteps": int(self.num_timesteps),
            "sortino_ratio": float(val_sortino),
            "total_return": float(val_metrics["return"]),
            "max_drawdown": float(val_metrics["max_drawdown"]),
            "win_rate": float(val_metrics["win_rate"]),
            "improved": bool(improved),
        }
        self.evaluations.append(row)

        if improved:
            self.best_val_sortino = float(val_sortino)
            self.best_step = int(self.num_timesteps)
            self.patience_counter = 0
            self.model.save(str(self.best_model_path))
            logger.info(
                "Validation improved @ %s steps | sortino=%.4f total_return=%.4f max_drawdown=%.4f",
                self.num_timesteps,
                val_sortino,
                val_metrics["return"],
                val_metrics["max_drawdown"],
            )
        else:
            self.patience_counter += 1
            logger.info(
                "Validation @ %s steps | sortino=%.4f total_return=%.4f max_drawdown=%.4f",
                self.num_timesteps,
                val_sortino,
                val_metrics["return"],
                val_metrics["max_drawdown"],
            )

        if self.patience is not None and self.patience > 0 and self.patience_counter >= self.patience:
            logger.info(
                "Early stopping at step %s: no validation Sortino improvement for %s checks",
                self.num_timesteps,
                self.patience,
            )
            return False

        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the anti-overfitting PPO allocator.")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument(
        "--patience-evals",
        type=int,
        default=0,
        help="Set > 0 to enable early stopping after this many validation checks without improvement.",
    )
    parser.add_argument("--learning-rate", type=float, default=0.00005)
    parser.add_argument("--n-steps", type=int, default=8_192)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.1)
    parser.add_argument("--ent-coef", type=float, default=0.05)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--stats-window-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--tb-log-name", type=str, default="ppo_v2_regime_aware")
    parser.add_argument("--progress-bar", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BASE_DIR / "models" / "ppo_agent.zip"),
    )
    parser.add_argument(
        "--best-model-path",
        type=str,
        default=str(BASE_DIR / "models" / "ppo_agent_best.zip"),
    )
    parser.add_argument(
        "--metadata-path",
        type=str,
        default=str(BASE_DIR / "models" / "ppo_agent_metadata.json"),
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default=str(BASE_DIR / "reports" / "ppo_agent_performance.md"),
    )
    parser.add_argument(
        "--tensorboard-log-dir",
        type=str,
        default=str(LOGS_DIR / "ppo_tensorboard"),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_table_block(df: pd.DataFrame, float_precision: int = 4) -> str:
    if df.empty:
        return "```text\n(no rows)\n```\n"
    table = df.copy()
    float_cols = table.select_dtypes(include=[np.number]).columns
    for col in float_cols:
        table[col] = table[col].map(lambda x: f"{x:.{float_precision}f}" if pd.notna(x) else "nan")
    return f"```text\n{table.to_string(index=False)}\n```\n"


def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (x * mask.unsqueeze(-1)).sum(dim=1) / denom


def enforce_weight_cap(weights: np.ndarray, availability: np.ndarray, max_weight: float) -> np.ndarray:
    weights = weights.astype(np.float64)
    weights[~availability.astype(bool)] = 0.0
    active_count = int(availability.sum())
    if active_count == 0:
        return np.zeros_like(weights, dtype=np.float32)

    cap = max(max_weight, 1.0 / active_count)
    remaining = 1.0
    free = availability.astype(bool).copy()
    output = np.zeros_like(weights)

    while free.any():
        free_weights = weights[free]
        total_free = free_weights.sum()
        if total_free <= 0:
            output[free] = remaining / free.sum()
            break

        proposed = remaining * free_weights / total_free
        clipped = proposed > cap + 1e-12
        if not clipped.any():
            output[free] = proposed
            break

        free_indices = np.where(free)[0]
        clipped_indices = free_indices[clipped]
        output[clipped_indices] = cap
        remaining = 1.0 - output.sum()
        free[clipped_indices] = False
        weights[clipped_indices] = 0.0

    if output.sum() <= 0:
        output[availability.astype(bool)] = 1.0 / active_count
    else:
        output /= output.sum()
    return output.astype(np.float32)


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


def load_json(path: Path) -> dict:
    assert path.exists(), f"Missing JSON file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_metadata(path: Path) -> ModelMetadata:
    payload = load_json(path)
    return ModelMetadata(
        feature_cols=payload["feature_cols"],
        means=payload["standardizer_mean"],
        stds=payload["standardizer_std"],
        seq_len=payload.get("seq_len"),
        ticker_universe=payload.get("ticker_universe"),
        edge_threshold=payload.get("edge_threshold"),
    )


def load_daily_data() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for split_name, file_name in SPLIT_FILE_NAMES.items():
        path = BASE_DIR / "data" / "features_with_hmm" / file_name
        assert path.exists(), f"Missing PPO source file: {path}"
        frame = pd.read_parquet(path).copy()
        frame["source_split"] = split_name
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)
    duplicates = combined.duplicated(subset=["ticker", "date"], keep=False)
    assert not duplicates.any(), "Duplicate ticker/date rows found across PPO split source files"
    logger.info("Loaded combined PPO source data: %s rows x %s columns", len(combined), len(combined.columns))
    return combined


def augment_daily_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dollar_volume"] = pd.to_numeric(out["close"], errors="coerce") * pd.to_numeric(out["volume"], errors="coerce")
    out["return_7d"] = out.groupby("ticker", sort=False)["close"].pct_change(7)
    out["dollar_volume_change_7d"] = out.groupby("ticker", sort=False)["dollar_volume"].pct_change(7)
    return out


def load_trained_models(device: torch.device) -> tuple[VolRegimeLSTM, TrendRegimeLSTM, CrossRegimeGNN, dict[str, ModelMetadata]]:
    vol_meta = load_model_metadata(BASE_DIR / "models" / "vol_regime_lstm_metadata.json")
    trend_meta = load_model_metadata(BASE_DIR / "models" / "trend_regime_lstm_metadata.json")
    cross_meta = load_model_metadata(BASE_DIR / "models" / "cross_regime_gnn_metadata.json")

    vol_model = VolRegimeLSTM(input_dim=len(vol_meta.feature_cols)).to(device)
    trend_model = TrendRegimeLSTM(input_dim=len(trend_meta.feature_cols)).to(device)
    cross_model = CrossRegimeGNN(input_dim=len(cross_meta.feature_cols)).to(device)

    vol_model.load_state_dict(torch.load(BASE_DIR / "models" / "vol_regime_lstm.pt", map_location=device))
    trend_model.load_state_dict(torch.load(BASE_DIR / "models" / "trend_regime_lstm.pt", map_location=device))
    cross_model.load_state_dict(torch.load(BASE_DIR / "models" / "cross_regime_gnn.pt", map_location=device))

    vol_model.eval()
    trend_model.eval()
    cross_model.eval()

    return vol_model, trend_model, cross_model, {
        "vol": vol_meta,
        "trend": trend_meta,
        "cross": cross_meta,
    }


def standardize_window(window: pd.DataFrame, metadata: ModelMetadata) -> np.ndarray | None:
    values: list[np.ndarray] = []
    for feature in metadata.feature_cols:
        series = pd.to_numeric(window[feature], errors="coerce")
        scaled = (series - metadata.means[feature]) / metadata.stds[feature]
        values.append(scaled.to_numpy(dtype=np.float32))
    matrix = np.column_stack(values).astype(np.float32)
    if not np.isfinite(matrix).all():
        return None
    return matrix


def predict_sequence_model_for_date(
    model: nn.Module,
    metadata: ModelMetadata,
    ticker_groups: dict[str, pd.DataFrame],
    current_date: pd.Timestamp,
    device: torch.device,
) -> np.ndarray | None:
    probs: list[np.ndarray] = []

    for group in ticker_groups.values():
        window = group.loc[group["date"] <= current_date].tail(metadata.seq_len)
        if len(window) < int(metadata.seq_len):
            continue

        matrix = standardize_window(window, metadata)
        if matrix is None:
            continue

        with torch.no_grad():
            inputs = torch.from_numpy(matrix).unsqueeze(0).to(device)
            logits, _ = model(inputs)
            prob = torch.softmax(logits, dim=1).cpu().numpy()[0]
        probs.append(prob)

    if not probs:
        return None

    return np.mean(np.stack(probs), axis=0).astype(np.float32)


def predict_cross_model_for_date(
    model: CrossRegimeGNN,
    metadata: ModelMetadata,
    date_group: pd.DataFrame,
    device: torch.device,
) -> np.ndarray | None:
    ticker_universe = metadata.ticker_universe or sorted(date_group["ticker"].dropna().astype(str).unique().tolist())
    ticker_to_idx = {ticker: idx for idx, ticker in enumerate(ticker_universe)}
    x = np.zeros((len(ticker_universe), len(metadata.feature_cols)), dtype=np.float32)
    mask = np.zeros(len(ticker_universe), dtype=np.float32)

    valid_rows = date_group.dropna(subset=metadata.feature_cols)
    if valid_rows.empty:
        return None

    for _, row in valid_rows.iterrows():
        ticker = str(row["ticker"])
        if ticker not in ticker_to_idx:
            continue
        idx = ticker_to_idx[ticker]
        values = []
        for feature in metadata.feature_cols:
            value = (float(row[feature]) - metadata.means[feature]) / metadata.stds[feature]
            values.append(value)
        x[idx] = np.asarray(values, dtype=np.float32)
        mask[idx] = 1.0

    if mask.sum() == 0:
        return None

    adjacency = compute_similarity_adjacency(x, mask, metadata.edge_threshold or 0.3)
    with torch.no_grad():
        features = torch.from_numpy(x).unsqueeze(0).to(device)
        adj = torch.from_numpy(adjacency).unsqueeze(0).to(device)
        node_mask = torch.from_numpy(mask).unsqueeze(0).to(device)
        logits, _ = model(features, adj, node_mask)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return probs.astype(np.float32)


def compute_weekly_state_rows(
    daily_df: pd.DataFrame,
    vol_model: VolRegimeLSTM,
    trend_model: TrendRegimeLSTM,
    cross_model: CrossRegimeGNN,
    metadata: dict[str, ModelMetadata],
    device: torch.device,
) -> tuple[list[dict], list[str]]:
    ticker_groups = {ticker: group.reset_index(drop=True) for ticker, group in daily_df.groupby("ticker", sort=False)}
    date_groups = {date: group.reset_index(drop=True) for date, group in daily_df.groupby("date", sort=True)}
    ticker_universe = sorted(daily_df["ticker"].dropna().astype(str).unique().tolist())

    close_pivot = (
        daily_df.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
        .sort_index()
    )
    weekly_dates = [date for date in close_pivot.index if pd.Timestamp(date).weekday() == 6]

    rows: list[dict] = []
    last_regime: tuple[int, int, int] | None = None
    days_since_regime_change = 0.0

    for current_date, next_date in zip(weekly_dates[:-1], weekly_dates[1:]):
        current_group = date_groups[current_date]
        next_group = date_groups[next_date]
        current_splits = current_group["source_split"].dropna().astype(str).unique().tolist()
        next_splits = next_group["source_split"].dropna().astype(str).unique().tolist()
        assert len(current_splits) == 1, f"Expected one source split for {current_date}, found {current_splits}"
        assert len(next_splits) == 1, f"Expected one source split for {next_date}, found {next_splits}"
        current_split = current_splits[0]
        next_split = next_splits[0]
        if current_split != next_split:
            continue

        vol_probs = predict_sequence_model_for_date(vol_model, metadata["vol"], ticker_groups, current_date, device)
        trend_probs = predict_sequence_model_for_date(trend_model, metadata["trend"], ticker_groups, current_date, device)
        cross_probs = predict_cross_model_for_date(cross_model, metadata["cross"], current_group, device)

        if vol_probs is None or trend_probs is None or cross_probs is None:
            continue

        dollar_volume = current_group["dollar_volume"].dropna()
        total_dollar_volume = float(dollar_volume.sum()) if len(dollar_volume) else np.nan
        btc_rows = current_group.loc[current_group["ticker"] == "BTC-USDT", "dollar_volume"]
        btc_dollar_volume = float(btc_rows.iloc[0]) if not btc_rows.empty and pd.notna(btc_rows.iloc[0]) else np.nan
        btc_dollar_volume_share = btc_dollar_volume / total_dollar_volume if total_dollar_volume and np.isfinite(total_dollar_volume) else np.nan

        market_return_7d = float(pd.to_numeric(current_group["return_7d"], errors="coerce").mean(skipna=True))
        market_volume_change_7d = float(pd.to_numeric(current_group["dollar_volume_change_7d"], errors="coerce").mean(skipna=True))
        market_realized_vol_20d = float(pd.to_numeric(current_group["realized_vol_20d"], errors="coerce").mean(skipna=True))

        if not np.isfinite([btc_dollar_volume_share, market_return_7d, market_volume_change_7d, market_realized_vol_20d]).all():
            continue

        dominant_regime = (
            int(np.argmax(vol_probs)),
            int(np.argmax(trend_probs)),
            int(np.argmax(cross_probs)),
        )
        if last_regime is None:
            days_since_regime_change = 0.0
        elif dominant_regime == last_regime:
            days_since_regime_change += 7.0
        else:
            days_since_regime_change = 0.0
        last_regime = dominant_regime

        current_close = close_pivot.loc[current_date].reindex(ticker_universe)
        next_close = close_pivot.loc[next_date].reindex(ticker_universe)
        availability = (current_close.notna() & next_close.notna() & (current_close > 0)).to_numpy(dtype=np.float32)
        if availability.sum() == 0:
            continue

        returns = np.zeros(len(ticker_universe), dtype=np.float32)
        valid = availability.astype(bool)
        returns[valid] = (next_close[valid] / current_close[valid] - 1.0).to_numpy(dtype=np.float32)

        fixed_state = np.concatenate(
            [
                vol_probs,
                trend_probs,
                cross_probs,
                np.asarray(
                    [
                        btc_dollar_volume_share,
                        market_return_7d,
                        market_volume_change_7d,
                        market_realized_vol_20d,
                        days_since_regime_change,
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)

        if not np.isfinite(fixed_state).all():
            continue

        rows.append(
            {
                "split_name": current_split,
                "date": pd.Timestamp(current_date).strftime("%Y-%m-%d"),
                "fixed_state": fixed_state,
                "asset_returns": returns,
                "availability": availability,
                "dominant_vol": dominant_regime[0],
                "dominant_trend": dominant_regime[1],
                "dominant_cross": dominant_regime[2],
            }
        )

    assert rows, "Failed to build weekly PPO state rows"
    return rows, ticker_universe


def build_weekly_bundles(rows: list[dict], tickers: list[str]) -> dict[str, WeeklyStateBundle]:
    def make_bundle(split_name: str) -> WeeklyStateBundle:
        split_rows = [row for row in rows if row["split_name"] == split_name]
        assert split_rows, f"No weekly PPO {split_name} rows found"
        return WeeklyStateBundle(
            split_name=split_name,
            dates=[row["date"] for row in split_rows],
            fixed_states=np.stack([row["fixed_state"] for row in split_rows]).astype(np.float32),
            asset_returns=np.stack([row["asset_returns"] for row in split_rows]).astype(np.float32),
            availability=np.stack([row["availability"] for row in split_rows]).astype(np.float32),
            dominant_cross=np.asarray([row["dominant_cross"] for row in split_rows], dtype=np.int64),
            dominant_vol=np.asarray([row["dominant_vol"] for row in split_rows], dtype=np.int64),
            dominant_trend=np.asarray([row["dominant_trend"] for row in split_rows], dtype=np.int64),
            tickers=tickers,
        )

    bundles = {split_name: make_bundle(split_name) for split_name in SPLIT_FILE_NAMES}
    for name, bundle in bundles.items():
        logger.info("%s PPO weeks: %s", name, len(bundle.dates))
    return bundles


def compute_episode_metrics(
    weekly_returns: list[float],
    turnovers: list[float],
    exposures: list[float],
    concentrations: list[float],
    cash_history: list[float],
    current_drawdowns: list[float],
    initial_capital: float,
    final_value: float,
) -> dict[str, float]:
    returns = np.asarray(weekly_returns, dtype=np.float64)
    turnovers_arr = np.asarray(turnovers, dtype=np.float64) if turnovers else np.asarray([0.0])
    exposures_arr = np.asarray(exposures, dtype=np.float64) if exposures else np.asarray([0.0])
    concentrations_arr = np.asarray(concentrations, dtype=np.float64) if concentrations else np.asarray([0.0])
    cash_arr = np.asarray(cash_history, dtype=np.float64) if cash_history else np.asarray([1.0])
    drawdowns = np.asarray(current_drawdowns, dtype=np.float64) if current_drawdowns else np.asarray([0.0])

    if len(returns) == 0:
        return {
            "sortino_ratio": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "total_return": 0.0,
            "avg_turnover": 0.0,
            "avg_exposure": 0.0,
            "avg_concentration": 0.0,
            "avg_cash_pct": 1.0,
            "final_value": initial_capital,
        }

    negative_returns = returns[returns < 0]
    downside_std = float(np.std(negative_returns)) + 1e-8 if len(negative_returns) > 0 else 0.01
    returns_std = float(np.std(returns)) + 1e-8
    mean_return = float(np.mean(returns))

    sortino = mean_return / downside_std
    sharpe = mean_return / returns_std
    max_drawdown = -float(drawdowns.max()) if len(drawdowns) else 0.0

    return {
        "sortino_ratio": float(sortino),
        "sharpe_ratio": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "win_rate": float((returns > 0).mean()),
        "total_return": float(final_value / initial_capital - 1.0),
        "avg_turnover": float(turnovers_arr.mean()),
        "avg_exposure": float(exposures_arr.mean()),
        "avg_concentration": float(concentrations_arr.mean()),
        "avg_cash_pct": float(cash_arr.mean()),
        "final_value": float(final_value),
    }


def rollout_policy(model: PPO, env: gym.Env, deterministic: bool) -> RolloutResult:
    obs, _ = env.reset()
    records: list[dict] = []
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        record = dict(info)
        record["reward"] = reward
        records.append(record)
        if terminated or truncated:
            metrics = info["episode_metrics"]
            break
    return RolloutResult(metrics=metrics, steps=pd.DataFrame(records))


def rollout_strategy(env: gym.Env, action_fn: Callable[[np.ndarray, gym.Env], np.ndarray]) -> RolloutResult:
    obs, _ = env.reset()
    records: list[dict] = []
    while True:
        action = action_fn(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        record = dict(info)
        record["reward"] = reward
        records.append(record)
        if terminated or truncated:
            metrics = info["episode_metrics"]
            break
    return RolloutResult(metrics=metrics, steps=pd.DataFrame(records))


def equal_weight_action(_: np.ndarray, env: gym.Env) -> np.ndarray:
    base_env = env.unwrapped
    action = np.zeros(1 + base_env.num_assets, dtype=np.float32)
    action[0] = 1.0
    return action


def btc_only_action(_: np.ndarray, env: gym.Env) -> np.ndarray:
    base_env = env.unwrapped
    action = np.full(1 + base_env.num_assets, -1.0, dtype=np.float32)
    action[0] = 1.0
    btc_idx = base_env.bundle.tickers.index("BTC-USDT")
    action[1 + btc_idx] = 1.0
    return action


def build_env(
    bundle: WeeklyStateBundle,
    obs_rms: RunningMeanStd,
    update_stats: bool,
    seed: int,
) -> gym.Env:
    return ObservationNormalizer(
        RegimeAwarePortfolioEnv(bundle=bundle, seed=seed),
        shared_obs_rms=obs_rms,
        update_stats=update_stats,
    )


def save_metadata(
    metadata_path: Path,
    args: argparse.Namespace,
    bundles: dict[str, WeeklyStateBundle],
    tickers: list[str],
    callback: ValidationCallback,
    metrics_by_split: dict[str, dict[str, float]],
    obs_rms: RunningMeanStd,
) -> None:
    train_val_gap = metrics_by_split["train"]["sortino_ratio"] - metrics_by_split["val"]["sortino_ratio"]
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "state_dim": STATE_DIM,
        "regime_state_dim": REGIME_DIM,
        "market_feature_names": MARKET_FEATURE_NAMES,
        "portfolio_feature_names": PORTFOLIO_FEATURE_NAMES,
        "ticker_universe": tickers,
        "split_week_counts": {name: len(bundle.dates) for name, bundle in bundles.items()},
        "observation_normalizer": {
            "normalized_slice": [OBS_CONTEXT_SLICE.start, OBS_CONTEXT_SLICE.stop],
            "mean": obs_rms.mean.tolist(),
            "var": obs_rms.var.tolist(),
        },
        "training_args": {
            "total_timesteps": args.total_timesteps,
            "eval_freq": args.eval_freq,
            "patience_evals": args.patience_evals,
            "early_stopping_enabled": bool(args.patience_evals > 0),
            "learning_rate": args.learning_rate,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "max_grad_norm": args.max_grad_norm,
            "stats_window_size": args.stats_window_size,
            "seed": args.seed,
            "device": args.device,
            "tb_log_name": args.tb_log_name,
        },
        "feature_extractor": {
            "class": "RegimeAttentionExtractor",
            "features_dim": 128,
            "reliability_prior": [0.98] * 4 + [0.33] * 5 + [0.85] * 3,
        },
        "best_validation_sortino": callback.best_val_sortino,
        "best_validation_step": callback.best_step,
        "train_val_sortino_gap": train_val_gap,
        "report_metrics": metrics_by_split,
        "implementation_notes": [
            "Regime probabilities remain in raw probability space for attention weighting.",
            "Context slice only is normalized with shared running statistics.",
            "External PPO split files are used directly: train=2020-2022, val=2023, test=2024, holdout=2025.",
            "Weekly rows are skipped across split boundaries so rewards never cross from one evaluation period into the next.",
            "Best checkpoint selected by validation Sortino ratio.",
        ],
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved %s", metadata_path)


def generate_report(
    report_path: Path,
    args: argparse.Namespace,
    bundles: dict[str, WeeklyStateBundle],
    callback: ValidationCallback,
    metrics_by_split: dict[str, dict[str, float]],
    baseline_metrics: dict[str, dict[str, dict[str, float]]],
    metadata_path: Path,
    model_path: Path,
    best_model_path: Path,
) -> None:
    train_val_gap = metrics_by_split["train"]["sortino_ratio"] - metrics_by_split["val"]["sortino_ratio"]
    validation_target_hit = metrics_by_split["val"]["sortino_ratio"] > 0.3
    catastrophic_loss_avoided = metrics_by_split["val"]["total_return"] > -0.30

    report: list[str] = []
    report.append("# PPO Agent Performance Report\n")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    report.append("## Summary\n")
    report.append(f"- State dimension: {STATE_DIM}\n")
    report.append("- Regime extractor: RegimeAttentionExtractor with reliability prior\n")
    report.append("- Observation normalization: context slice only (market + portfolio)\n")
    report.append(f"- Weekly rebalancing cadence: Sunday\n")
    report.append(f"- Ticker universe ({len(bundles['train'].tickers)}): {', '.join(bundles['train'].tickers)}\n")
    report.append(f"- Total timesteps: {args.total_timesteps}\n")
    report.append(f"- Early stopping enabled: {args.patience_evals > 0}\n")
    report.append(f"- Best validation Sortino: {callback.best_val_sortino:.4f}\n")
    report.append(f"- Best validation checkpoint step: {callback.best_step}\n")
    report.append(f"- Train-Val Sortino gap: {train_val_gap:.4f}\n")
    report.append(f"- Validation target > 0.3 achieved: {validation_target_hit}\n")
    report.append(f"- Validation catastrophic loss avoided (> -30% return): {catastrophic_loss_avoided}\n")
    report.append(f"- Saved final model: {model_path}\n")
    report.append(f"- Saved best model: {best_model_path}\n")
    report.append(f"- Saved metadata: {metadata_path}\n")
    for split_name, bundle in bundles.items():
        report.append(f"- {split_name} weeks: {len(bundle.dates)}\n")
    report.append("\n")

    report.append("## Validation History\n")
    history_df = pd.DataFrame(callback.evaluations)
    report.append(format_table_block(history_df))

    report.append("## PPO Metrics\n")
    metrics_df = pd.DataFrame(metrics_by_split).transpose().reset_index().rename(columns={"index": "split"})
    report.append(format_table_block(metrics_df))

    for baseline_name, per_split in baseline_metrics.items():
        report.append(f"## Baseline: {baseline_name}\n")
        baseline_df = pd.DataFrame(per_split).transpose().reset_index().rename(columns={"index": "split"})
        report.append(format_table_block(baseline_df))

    report.append("## Relative Comparison\n")
    comparison_rows: list[dict[str, float | str]] = []
    for split_name, ppo_metrics in metrics_by_split.items():
        for baseline_name, per_split in baseline_metrics.items():
            baseline = per_split[split_name]
            comparison_rows.append(
                {
                    "split": split_name,
                    "baseline": baseline_name,
                    "ppo_sortino_delta": ppo_metrics["sortino_ratio"] - baseline["sortino_ratio"],
                    "ppo_total_return_delta": ppo_metrics["total_return"] - baseline["total_return"],
                    "ppo_max_drawdown_delta": ppo_metrics["max_drawdown"] - baseline["max_drawdown"],
                }
            )
    report.append(format_table_block(pd.DataFrame(comparison_rows)))

    report_path.write_text("".join(report), encoding="utf-8")
    logger.info("Saved %s", report_path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)

    logger.info("=" * 80)
    logger.info("PPO META-AGENT TRAINING V2")
    logger.info("=" * 80)
    logger.info("Device: %s", device)
    logger.info(
        "Starting PPO training with %s timesteps. Large default runs are expected to take substantial CPU time.",
        args.total_timesteps,
    )

    model_path = Path(args.model_path)
    best_model_path = Path(args.best_model_path)
    metadata_path = Path(args.metadata_path)
    report_path = Path(args.report_path)
    tensorboard_log_dir = Path(args.tensorboard_log_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tensorboard_log_dir.mkdir(parents=True, exist_ok=True)

    daily_df = augment_daily_data(load_daily_data())
    vol_model, trend_model, cross_model, model_metadata = load_trained_models(device)
    rows, tickers = compute_weekly_state_rows(daily_df, vol_model, trend_model, cross_model, model_metadata, device)
    bundles = build_weekly_bundles(rows, tickers)

    shared_obs_rms = RunningMeanStd(shape=(CONTEXT_DIM,))
    train_vec_env = DummyVecEnv(
        [
            lambda: build_env(
                bundle=bundles["train"],
                obs_rms=shared_obs_rms,
                update_stats=True,
                seed=args.seed,
            )
        ]
    )
    val_env = build_env(bundles["val"], shared_obs_rms, update_stats=False, seed=args.seed)

    callback = ValidationCallback(
        val_env=val_env,
        best_model_path=best_model_path,
        check_freq=args.eval_freq,
        patience=args.patience_evals if args.patience_evals > 0 else None,
        verbose=1,
    )
    if args.patience_evals > 0:
        logger.info("Early stopping enabled with patience=%s validation checks.", args.patience_evals)
    else:
        logger.info("Early stopping disabled; training will run until %s timesteps.", args.total_timesteps)

    policy_kwargs = dict(
        features_extractor_class=RegimeAttentionExtractor,
        features_extractor_kwargs=dict(features_dim=128),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        activation_fn=nn.ReLU,
        normalize_images=False,
    )

    model = PPO(
        "MlpPolicy",
        train_vec_env,
        policy_kwargs=policy_kwargs,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        clip_range_vf=None,
        normalize_advantage=True,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        use_sde=False,
        sde_sample_freq=-1,
        target_kl=None,
        stats_window_size=args.stats_window_size,
        tensorboard_log=str(tensorboard_log_dir),
        verbose=1,
        seed=args.seed,
        device=str(device),
    )

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callback,
        log_interval=args.log_interval,
        tb_log_name=args.tb_log_name,
        reset_num_timesteps=True,
        progress_bar=args.progress_bar,
    )
    model.save(str(model_path))
    logger.info("Saved final PPO model to %s", model_path)

    if not best_model_path.exists():
        logger.info("Validation callback did not write a best checkpoint; saving final model as best.")
        model.save(str(best_model_path))

    best_model = PPO.load(str(best_model_path), device=str(device))

    metrics_by_split: dict[str, dict[str, float]] = {}
    baseline_metrics: dict[str, dict[str, dict[str, float]]] = {
        "EqualWeight": {},
        "BTCOnly": {},
    }

    for split_name, bundle in bundles.items():
        eval_env = build_env(bundle, shared_obs_rms, update_stats=False, seed=args.seed)
        ppo_result = rollout_policy(best_model, eval_env, deterministic=True)
        metrics_by_split[split_name] = ppo_result.metrics

        eq_env = build_env(bundle, shared_obs_rms, update_stats=False, seed=args.seed)
        btc_env = build_env(bundle, shared_obs_rms, update_stats=False, seed=args.seed)
        baseline_metrics["EqualWeight"][split_name] = rollout_strategy(eq_env, equal_weight_action).metrics
        baseline_metrics["BTCOnly"][split_name] = rollout_strategy(btc_env, btc_only_action).metrics

    save_metadata(
        metadata_path=metadata_path,
        args=args,
        bundles=bundles,
        tickers=tickers,
        callback=callback,
        metrics_by_split=metrics_by_split,
        obs_rms=shared_obs_rms,
    )
    generate_report(
        report_path=report_path,
        args=args,
        bundles=bundles,
        callback=callback,
        metrics_by_split=metrics_by_split,
        baseline_metrics=baseline_metrics,
        metadata_path=metadata_path,
        model_path=model_path,
        best_model_path=best_model_path,
    )

    logger.info("Best validation Sortino: %.4f", callback.best_val_sortino)
    logger.info("Train-Val Sortino gap: %.4f", metrics_by_split["train"]["sortino_ratio"] - metrics_by_split["val"]["sortino_ratio"])
    logger.info("Test Sortino: %.4f", metrics_by_split["test"]["sortino_ratio"])
    logger.info("Holdout Sortino: %.4f", metrics_by_split["holdout"]["sortino_ratio"])
    logger.info("=" * 80)
    logger.info("PPO META-AGENT TRAINING COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
