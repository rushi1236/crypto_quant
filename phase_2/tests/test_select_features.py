import pandas as pd

from scripts.select_features import finalize_top_features, prune_correlated_features


def test_prune_correlated_features_keeps_first_ranked_feature():
    analysis_df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "f2": [1.01, 2.01, 3.01, 4.01, 5.01],
            "f3": [5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )

    kept, dropped, _ = prune_correlated_features(
        analysis_df=analysis_df,
        ordered_features=["f1", "f2", "f3"],
        threshold=0.90,
    )

    assert kept == ["f1"]
    assert dropped[0]["dropped_feature"] == "f2"
    assert dropped[0]["kept_feature"] == "f1"
    assert dropped[1]["dropped_feature"] == "f3"


def test_finalize_top_features_fills_when_threshold_too_strict():
    mi_scores = pd.Series(
        {
            "a": 0.20,
            "b": 0.04,
            "c": 0.03,
            "d": 0.02,
        }
    )

    selected = finalize_top_features(
        ranked_features=["a", "b", "c", "d"],
        mi_scores=mi_scores,
        top_k=3,
        threshold=0.05,
    )

    assert selected == ["a", "b", "c"]
