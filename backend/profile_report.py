"""Builds the structured acoustic speaker-profile report.

The output mirrors a forensic screening layout: a plain-language summary, the
gender/age confidence distributions, an acoustic-profile breakdown with
human-readable "readings", the methodology (and reference metrics when a
trained model is used), and limitations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .profile import AcousticFeatures, ProfilePrediction

_HEURISTIC_METHOD = (
    "Acoustic-screening baseline: gender and age bands are derived directly "
    "from interpretable voice measurements (F0, formants, jitter, HNR). This "
    "is a transparent heuristic, not a trained model — the confidences reflect "
    "acoustic separation only and are not validated accuracies. Train the "
    "multi-task CNN (scripts/train_profile_cnn.py) on labelled data and set "
    "PROFILE_BACKEND=cnn to replace this with model-based estimates."
)

_CNN_METHOD = (
    "A multi-task convolutional neural network over log-mel spectrograms (a "
    "shared backbone with one head per attribute). The figures below are from "
    "the reference cross-validation, computed with no speaker or language "
    "shared between train and test; the leak column shows how much a naive "
    "random split would over-state each score."
)

_LIMITATIONS = [
    "This is an acoustic screening estimate, not voice identification and not "
    "evidentiary forensics.",
    "Predicted attributes reflect population tendencies that overlap heavily "
    "between individuals.",
    "Age is a coarse band — voice carries only a weak, overlapping age signal; "
    "treat it as indicative only.",
    "Accuracy depends on recording quality and how well the speaker resembles "
    "the training population. Out-of-domain audio may degrade results.",
    "Short, noisy, or multi-speaker clips reduce reliability. Use a few seconds "
    "of clean single-speaker speech.",
]


def _confidence_band(p: float) -> str:
    if p >= 0.90:
        return "very_high"
    if p >= 0.80:
        return "high"
    if p >= 0.66:
        return "moderate"
    if p >= 0.55:
        return "low"
    return "very_low"


def _top(probs: dict[str, float]) -> tuple[str, float]:
    label = max(probs, key=lambda k: probs[k])
    return label, probs[label]


def _distribution(probs: dict[str, float]) -> list[dict]:
    return [
        {"label": label, "prob": round(float(p), 3), "percent": round(float(p) * 100.0, 1)}
        for label, p in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    ]


def _f0_reading(hz: float) -> str:
    if hz <= 0:
        return "no reliable pitch detected (unvoiced/noisy clip)"
    if hz < 140:
        return "low pitch — typical of male voices"
    if hz <= 180:
        return "mid pitch — male/female ranges overlap here"
    return "higher pitch — typical of female/child voices"


def _jitter_reading(pct: float) -> str:
    if pct >= 2.0:
        return "elevated perturbation — rough, breathy, or noisy clip"
    return "low perturbation — stable phonation"


def _hnr_reading(db: float) -> str:
    if db >= 15:
        return "clean harmonic voice"
    if db >= 7:
        return "some breathiness / background noise"
    return "low harmonics — breathy or noisy clip"


def _f3_reading(hz: float) -> str:
    if hz <= 0:
        return "third formant not estimated"
    if hz < 2700:
        return "lower formants suggest a longer vocal tract"
    return "higher formants suggest a shorter vocal tract"


def _acoustic_tables(f: AcousticFeatures) -> dict:
    return {
        "pitch": [
            {"measure": "F0 median", "value": f.f0_median_hz, "unit": "Hz",
             "reading": _f0_reading(f.f0_median_hz)},
            {"measure": "F0 std", "value": f.f0_std_semitones, "unit": "st", "reading": ""},
        ],
        "voice_quality": [
            {"measure": "jitter", "value": f.jitter_percent, "unit": "%",
             "reading": _jitter_reading(f.jitter_percent)},
            {"measure": "HNR", "value": f.hnr_db, "unit": "dB", "reading": _hnr_reading(f.hnr_db)},
        ],
        "resonance": [
            {"measure": "F1 median", "value": f.f1_hz, "unit": "Hz",
             "reading": "first formant — vowel openness"},
            {"measure": "F2 median", "value": f.f2_hz, "unit": "Hz",
             "reading": "second formant — vowel frontness"},
            {"measure": "F3 median", "value": f.f3_hz, "unit": "Hz", "reading": _f3_reading(f.f3_hz)},
        ],
        "spectral": [
            {"measure": "centroid mean", "value": f.spectral_centroid_hz, "unit": "Hz",
             "reading": "spectral brightness"},
        ],
        "prosody": [
            {"measure": "syllable rate", "value": f.syllable_rate_hz, "unit": "/s",
             "reading": f"≈ {f.syllable_rate_hz}/s (conversational ~4–6/s)"},
            {"measure": "voiced fraction", "value": f.voiced_fraction, "unit": "",
             "reading": "mostly voiced" if f.voiced_fraction >= 0.5 else "mixed voiced/unvoiced"},
        ],
    }


@dataclass
class ProfileReport:
    generated_at: str
    estimator: str
    is_trained: bool
    sample_rate: int
    duration_seconds: float
    fingerprint: str
    summary: dict
    distribution: dict
    acoustic: dict
    methodology: dict
    limitations: list[str] = field(default_factory=lambda: list(_LIMITATIONS))

    def to_dict(self) -> dict:
        return asdict(self)


def build_profile_report(
    *,
    features: AcousticFeatures,
    prediction: ProfilePrediction,
    estimator_name: str,
    is_trained: bool,
    sample_rate: int,
    duration_seconds: float,
    fingerprint: str,
) -> ProfileReport:
    gender_label, gender_p = _top(prediction.gender_probs)
    age_label, age_p = _top(prediction.age_probs)

    summary_text = (
        f"Based on the acoustic features of this clip, the estimated speaker "
        f"profile is gender {gender_label} ({gender_p * 100:.1f}%) and age "
        f"{age_label} ({age_p * 100:.1f}%). These are screening estimates "
        f"derived from voice acoustics and should be read as indicative, not "
        f"definitive."
    )

    methodology = {
        "text": _CNN_METHOD if is_trained else _HEURISTIC_METHOD,
        "metrics": prediction.metrics,
    }

    return ProfileReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        estimator=estimator_name,
        is_trained=is_trained,
        sample_rate=sample_rate,
        duration_seconds=round(float(duration_seconds), 3),
        fingerprint=fingerprint,
        summary={
            "gender": {"label": gender_label, "confidence": round(gender_p, 3),
                       "band": _confidence_band(gender_p)},
            "age": {"label": age_label, "confidence": round(age_p, 3),
                    "band": _confidence_band(age_p)},
            "text": summary_text,
        },
        distribution={
            "gender": _distribution(prediction.gender_probs),
            "age": _distribution(prediction.age_probs),
        },
        acoustic=_acoustic_tables(features),
        methodology=methodology,
    )
