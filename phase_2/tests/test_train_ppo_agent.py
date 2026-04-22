import gymnasium as gym
import numpy as np
import torch

from scripts.train_ppo_agent import (
    CONTEXT_DIM,
    MARKET_FEATURE_NAMES,
    PORTFOLIO_FEATURE_NAMES,
    REGIME_DIM,
    STATE_DIM,
    ObservationNormalizer,
    RegimeAttentionExtractor,
    RegimeAwarePortfolioEnv,
    SPLIT_FILE_NAMES,
    WeeklyStateBundle,
    build_weekly_bundles,
    enforce_weight_cap,
)


def build_bundle() -> WeeklyStateBundle:
    fixed_states = np.zeros((3, STATE_DIM - len(PORTFOLIO_FEATURE_NAMES)), dtype=np.float32)
    fixed_states[:, :REGIME_DIM] = np.asarray(
        [
            [0.6, 0.2, 0.1, 0.1, 0.05, 0.10, 0.40, 0.35, 0.10, 0.20, 0.50, 0.30],
            [0.4, 0.4, 0.1, 0.1, 0.10, 0.15, 0.30, 0.35, 0.10, 0.30, 0.40, 0.30],
            [0.3, 0.5, 0.1, 0.1, 0.20, 0.20, 0.25, 0.25, 0.10, 0.40, 0.30, 0.30],
        ],
        dtype=np.float32,
    )
    fixed_states[:, REGIME_DIM:] = np.asarray(
        [
            [0.55, 0.02, -0.10, 0.80, 7.0],
            [0.58, 0.01, 0.05, 0.70, 14.0],
            [0.60, -0.02, 0.10, 0.65, 21.0],
        ],
        dtype=np.float32,
    )

    return WeeklyStateBundle(
        split_name="train",
        dates=["2021-01-03", "2021-01-10", "2021-01-17"],
        fixed_states=fixed_states,
        asset_returns=np.asarray(
            [
                [0.10, -0.05, 0.00],
                [0.02, 0.01, -0.01],
                [0.00, 0.00, 0.00],
            ],
            dtype=np.float32,
        ),
        availability=np.asarray(
            [
                [1.0, 1.0, 0.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        ),
        dominant_cross=np.asarray([2, 1, 1], dtype=np.int64),
        dominant_vol=np.asarray([1, 1, 1], dtype=np.int64),
        dominant_trend=np.asarray([3, 2, 2], dtype=np.int64),
        tickers=["BTC-USDT", "ETH-USDT", "SOL-USDT"],
    )


def test_state_dimension_is_20():
    assert len(MARKET_FEATURE_NAMES) == 5
    assert len(PORTFOLIO_FEATURE_NAMES) == 3
    assert STATE_DIM == 20


def test_regime_attention_extractor_forward_shape():
    observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(STATE_DIM,), dtype=np.float32)
    extractor = RegimeAttentionExtractor(observation_space, features_dim=128)
    observations = torch.randn(4, STATE_DIM)

    features = extractor(observations)

    assert features.shape == (4, 128)


def test_observation_normalizer_keeps_regimes_and_normalizes_context():
    env = ObservationNormalizer(RegimeAwarePortfolioEnv(build_bundle(), seed=7), update_stats=True)
    obs, _ = env.reset()

    assert obs.shape == (STATE_DIM,)
    np.testing.assert_allclose(obs[:REGIME_DIM], build_bundle().fixed_states[0, :REGIME_DIM], atol=1e-6)
    assert np.isfinite(obs[REGIME_DIM:]).all()
    assert len(obs[REGIME_DIM:]) == CONTEXT_DIM


def test_enforce_weight_cap_respects_sum_and_availability():
    weights = np.asarray([0.9, 0.1, 0.5], dtype=np.float32)
    availability = np.asarray([1, 1, 0], dtype=np.float32)
    capped = enforce_weight_cap(weights, availability, max_weight=0.30)

    assert np.isclose(capped.sum(), 1.0)
    assert capped[2] == 0.0
    assert capped[0] <= 0.70
    assert capped[1] >= 0.30


def test_env_step_returns_valid_transition():
    env = RegimeAwarePortfolioEnv(build_bundle(), seed=7)
    obs, info = env.reset()

    assert obs.shape == (STATE_DIM,)
    assert "date" in info

    action = np.asarray([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
    next_obs, reward, terminated, truncated, step_info = env.step(action)

    assert next_obs.shape == (STATE_DIM,)
    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert "weekly_return" in step_info
    assert step_info["capital_allocation"] <= 0.9


def test_build_weekly_bundles_uses_explicit_split_names():
    tickers = ["BTC-USDT", "ETH-USDT"]
    rows = []
    for idx, split_name in enumerate(SPLIT_FILE_NAMES, start=1):
        rows.append(
            {
                "split_name": split_name,
                "date": f"202{idx}-01-0{idx}",
                "fixed_state": np.full(STATE_DIM - len(PORTFOLIO_FEATURE_NAMES), idx, dtype=np.float32),
                "asset_returns": np.asarray([0.01 * idx, -0.005 * idx], dtype=np.float32),
                "availability": np.asarray([1.0, 1.0], dtype=np.float32),
                "dominant_cross": 1,
                "dominant_vol": 0,
                "dominant_trend": 2,
            }
        )

    bundles = build_weekly_bundles(rows, tickers)

    assert list(bundles.keys()) == list(SPLIT_FILE_NAMES.keys())
    assert bundles["train"].dates == ["2021-01-01"]
    assert bundles["val"].dates == ["2022-01-02"]
    assert bundles["test"].dates == ["2023-01-03"]
    assert bundles["holdout"].dates == ["2024-01-04"]
