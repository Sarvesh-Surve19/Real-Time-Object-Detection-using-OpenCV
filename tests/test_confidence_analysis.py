from pathlib import Path

from src.analyze_confidence import load_scores


DATA = Path(__file__).parents[1] / "results" / "confidence_scores.csv"


def test_reported_scores_are_above_detection_threshold():
    rows = load_scores(DATA)
    scores = [row["confidence"] for row in rows]
    assert len(scores) == 4
    assert min(scores) >= 0.5


def test_reported_mean_confidence():
    rows = load_scores(DATA)
    scores = [row["confidence"] for row in rows]
    assert abs((sum(scores) / len(scores)) - 0.805) < 1e-9
