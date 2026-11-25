
import pytest

from verification.stability_analyzer import StabilityAnalyzer
from verification.verdict_aggregator import VerdictAggregator


def make_evidence(entailment, contradiction, neutral):
    return {
        "evidence_text": "Test evidence",
        "nli_scores": {
            "entailment": entailment,
            "contradiction": contradiction,
            "neutral": neutral,
        },
    }


def test_stable_verdict():
    aggregator = VerdictAggregator()
    analyzer = StabilityAnalyzer(aggregator)

    evidence = [
        make_evidence(0.95, 0.02, 0.03),
        make_evidence(0.90, 0.04, 0.06),
        make_evidence(0.92, 0.03, 0.05),
    ]

    result = analyzer.analyze(evidence, [1, 2, 3])

    assert result["is_stable"] is True
    assert result["stability_score"] == 1.0


def test_verdict_changes_with_evidence_size():
    aggregator = VerdictAggregator()
    analyzer = StabilityAnalyzer(aggregator)

    evidence = [
        make_evidence(0.95, 0.02, 0.03),
        make_evidence(0.02, 0.95, 0.03),
    ]

    result = analyzer.analyze(evidence, [1, 2])

    assert result["is_stable"] is False
    assert len(result["unique_verdicts"]) > 1


def test_empty_evidence():
    analyzer = StabilityAnalyzer(VerdictAggregator())

    result = analyzer.analyze([], [1, 3])

    assert result["is_stable"] is True
    assert result["stability_score"] == 1.0
    assert all(run["verdict"] == "Insufficient Evidence" for run in result["runs"])


def test_invalid_evidence_input():
    analyzer = StabilityAnalyzer(VerdictAggregator())

    with pytest.raises(ValueError):
        analyzer.analyze("invalid")


def test_invalid_evidence_sizes():
    analyzer = StabilityAnalyzer(VerdictAggregator())

    with pytest.raises(ValueError):
        analyzer.analyze([], [1, 0, 3])
