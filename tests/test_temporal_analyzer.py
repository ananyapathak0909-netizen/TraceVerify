
import pytest

from verification.temporal_analyzer import TemporalAnalyzer


def test_valid_claim_dates():
    analyzer = TemporalAnalyzer()

    records = [
        {"claim_date": "2020-08-25"},
        {"claim_date": "2020-08-25"},
        {"claim_date": "2021-01-10"},
    ]

    result = analyzer.analyze(records)

    assert result["valid_date_count"] == 3
    assert result["earliest_claim_date"] == "2020-08-25"
    assert result["latest_claim_date"] == "2021-01-10"
    assert result["inconsistent_claim_dates"] is True


def test_missing_dates():
    analyzer = TemporalAnalyzer()

    records = [
        {"claim_date": None},
        {"claim_date": ""},
    ]

    result = analyzer.analyze(records)

    assert result["missing_date_count"] == 2
    assert result["valid_date_count"] == 0


def test_invalid_date():
    analyzer = TemporalAnalyzer()

    records = [{"claim_date": "not-a-date"}]

    result = analyzer.analyze(records)

    assert result["invalid_date_count"] == 1


def test_empty_evidence():
    analyzer = TemporalAnalyzer()

    result = analyzer.analyze([])

    assert result["total_evidence_records"] == 0
    assert result["earliest_claim_date"] is None
    assert result["latest_claim_date"] is None


def test_publication_dates_not_claimed():
    analyzer = TemporalAnalyzer()

    result = analyzer.analyze([{"claim_date": "2020-08-25"}])

    assert result["source_publication_dates_available"] is False


def test_invalid_input():
    analyzer = TemporalAnalyzer()

    with pytest.raises(ValueError):
        analyzer.analyze("invalid")
