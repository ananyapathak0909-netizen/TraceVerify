
"""
TraceVerify: Temporal Analysis Module.

Analyzes claim-date metadata associated with evidence records.

Important:
This module does not infer source publication dates.
It analyzes claim_date only.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional


class TemporalAnalyzer:
    """Analyzes date consistency and completeness in evidence records."""

    @staticmethod
    def _parse_date(value: Any) -> Optional[datetime]:
        """Parse a date safely. Return None if missing or invalid."""
        if value is None:
            return None

        try:
            parsed = datetime.strptime(str(value).strip(), "%Y-%m-%d")
            return parsed
        except (ValueError, TypeError):
            return None

    def analyze(
        self,
        evidence_records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:

        if not isinstance(evidence_records, list):
            raise ValueError("evidence_records must be a list.")

        valid_dates = []
        missing_count = 0
        invalid_count = 0

        for index, record in enumerate(evidence_records):
            if not isinstance(record, dict):
                raise ValueError(
                    f"Evidence record at index {index} must be a dictionary."
                )

            raw_date = record.get("claim_date")

            if raw_date is None or str(raw_date).strip() == "":
                missing_count += 1
                continue

            parsed_date = self._parse_date(raw_date)

            if parsed_date is None:
                invalid_count += 1
                continue

            valid_dates.append(parsed_date)

        unique_dates = sorted(set(valid_dates))

        if unique_dates:
            earliest_date = unique_dates[0].date().isoformat()
            latest_date = unique_dates[-1].date().isoformat()
            date_span_days = (unique_dates[-1] - unique_dates[0]).days
        else:
            earliest_date = None
            latest_date = None
            date_span_days = None

        inconsistent_dates = len(unique_dates) > 1

        return {
            "total_evidence_records": len(evidence_records),
            "valid_date_count": len(valid_dates),
            "missing_date_count": missing_count,
            "invalid_date_count": invalid_count,
            "unique_claim_dates": [
                date.date().isoformat() for date in unique_dates
            ],
            "earliest_claim_date": earliest_date,
            "latest_claim_date": latest_date,
            "claim_date_span_days": date_span_days,
            "inconsistent_claim_dates": inconsistent_dates,
            "source_publication_dates_available": False,
            "interpretation": (
                "Evidence records contain multiple claim dates."
                if inconsistent_dates
                else "No conflicting claim dates were found."
            ),
            "limitation": (
                "This analysis uses claim_date metadata only. "
                "It does not measure source publication freshness "
                "or establish when an evidence passage became available."
            ),
        }
