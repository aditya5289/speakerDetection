"""Forensic report generation.

Produces a structured, JSON-serializable report for a questioned audio sample:
the ranked candidate speakers, the verification decision against the top match,
an interpretation band (for analyst guidance, not legal conclusions), and
provenance fingerprints.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np

from .embeddings import fingerprint
from .store import Match


def _interpretation(score: float, threshold: float) -> str:
    if score >= threshold:
        return "likely_same_speaker"
    if score >= threshold - 0.07:
        return "inconclusive"
    return "likely_different_speaker"


def _confidence_band(score: float) -> str:
    if score >= 0.92:
        return "very_high"
    if score >= 0.86:
        return "high"
    if score >= 0.78:
        return "moderate"
    if score >= 0.65:
        return "low"
    return "very_low"


@dataclass
class ForensicReport:
    generated_at: str
    embedder: str
    sample_rate: int
    duration_seconds: float
    threshold: float
    query_fingerprint: str
    top_match: dict | None
    decision: str
    confidence: str
    candidates: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def build_report(
    *,
    embedding: np.ndarray,
    matches: list[Match],
    embedder_name: str,
    sample_rate: int,
    duration_seconds: float,
    threshold: float,
) -> ForensicReport:
    candidates = [
        {
            "speaker_id": m.speaker_id,
            "name": m.name,
            "score": round(float(m.score), 4),
            "confidence": _confidence_band(float(m.score)),
        }
        for m in matches
    ]

    top = matches[0] if matches else None
    if top is not None:
        decision = _interpretation(float(top.score), threshold)
        confidence = _confidence_band(float(top.score))
        top_match = {
            "speaker_id": top.speaker_id,
            "name": top.name,
            "score": round(float(top.score), 4),
        }
    else:
        decision = "no_enrolled_speakers"
        confidence = "very_low"
        top_match = None

    notes: list[str] = []
    if duration_seconds < 3.0:
        notes.append(
            "Questioned sample is shorter than 3s; speaker embeddings are less "
            "reliable on short audio. Treat the result with caution."
        )
    if len(matches) >= 2:
        margin = float(matches[0].score) - float(matches[1].score)
        if margin < 0.05:
            notes.append(
                f"Top-2 score margin is small ({margin:.3f}); the top candidate is "
                "not clearly separated from the runner-up."
            )
    notes.append(
        "This automated analysis is decision support only and is not a "
        "definitive forensic identification."
    )

    return ForensicReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        embedder=embedder_name,
        sample_rate=sample_rate,
        duration_seconds=round(float(duration_seconds), 3),
        threshold=round(float(threshold), 4),
        query_fingerprint=fingerprint(embedding),
        top_match=top_match,
        decision=decision,
        confidence=confidence,
        candidates=candidates,
        notes=notes,
    )
