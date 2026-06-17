"""Tests for acoustic profiling: DSP features, heuristic estimator, report, API."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.audio import load_audio
from backend.main import app
from backend.profile import (
    AGE_LABELS,
    GENDER_LABELS,
    HeuristicProfileEstimator,
    extract_features,
)
from backend.profile_report import build_profile_report
from scripts.train_profile_cnn import parse_args, read_manifest

from .conftest import synth_wav_bytes

SR = 16000


def _samples(freq: float, seconds: float = 2.0, seed: int = 0) -> np.ndarray:
    data = synth_wav_bytes(freq=freq, seconds=seconds, sample_rate=SR, seed=seed)
    return load_audio(data, SR).samples


def test_f0_tracks_fundamental():
    feats_low = extract_features(_samples(140.0), SR)
    feats_high = extract_features(_samples(240.0), SR)
    assert 130.0 <= feats_low.f0_median_hz <= 150.0
    assert 225.0 <= feats_high.f0_median_hz <= 255.0
    assert 0.0 <= feats_low.voiced_fraction <= 1.0
    assert feats_low.voiced_fraction > 0.5  # steady tone is voiced


def test_features_handle_too_short_audio():
    feats = extract_features(np.zeros(10, dtype=np.float32), SR)
    assert feats.f0_median_hz == 0.0
    assert feats.voiced_fraction == 0.0


def test_heuristic_gender_monotonic_in_pitch():
    est = HeuristicProfileEstimator()
    low = est.predict(extract_features(_samples(110.0), SR), _samples(110.0), SR)
    high = est.predict(extract_features(_samples(240.0), SR), _samples(240.0), SR)
    # Higher pitch -> more likely female; lower pitch -> more likely male.
    assert high.gender_probs["female"] > low.gender_probs["female"]
    assert low.gender_probs["male"] > 0.5
    assert high.gender_probs["female"] > 0.5


def test_heuristic_probabilities_normalized():
    est = HeuristicProfileEstimator()
    pred = est.predict(extract_features(_samples(180.0), SR), _samples(180.0), SR)
    assert set(pred.gender_probs) == set(GENDER_LABELS)
    assert set(pred.age_probs) == set(AGE_LABELS)
    assert pred.gender_probs["male"] + pred.gender_probs["female"] == pytest.approx(1.0, abs=1e-3)
    assert sum(pred.age_probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert pred.metrics is None  # heuristic has no trained-model metrics


def test_build_profile_report_structure():
    feats = extract_features(_samples(150.0), SR)
    est = HeuristicProfileEstimator()
    pred = est.predict(feats, _samples(150.0), SR)
    report = build_profile_report(
        features=feats,
        prediction=pred,
        estimator_name=est.name,
        is_trained=est.is_trained,
        sample_rate=SR,
        duration_seconds=2.0,
        fingerprint="deadbeefdeadbeef",
    ).to_dict()

    assert report["summary"]["gender"]["label"] in GENDER_LABELS
    assert report["summary"]["age"]["label"] in AGE_LABELS
    assert report["summary"]["gender"]["band"] in {"very_high", "high", "moderate", "low", "very_low"}
    assert len(report["distribution"]["gender"]) == len(GENDER_LABELS)
    assert {"pitch", "voice_quality", "resonance", "spectral", "prosody"} <= set(report["acoustic"])
    assert report["methodology"]["metrics"] is None
    assert len(report["limitations"]) >= 3
    assert report["is_trained"] is False


def test_profile_endpoint():
    with TestClient(app) as client:
        r = client.post("/api/profile", files={"file": ("clip.wav", synth_wav_bytes(freq=140.0), "audio/wav")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["is_trained"] is False
        assert body["estimator"].startswith("heuristic")
        assert "f0_median_hz" in body["features"]
        rep = body["report"]
        assert rep["summary"]["gender"]["label"] in GENDER_LABELS
        assert "limitations" in rep


def test_profile_endpoint_rejects_empty():
    with TestClient(app) as client:
        r = client.post("/api/profile", files={"file": ("e.wav", b"", "audio/wav")})
        assert r.status_code == 400


def test_train_script_manifest_parsing(tmp_path):
    csv_path = tmp_path / "m.csv"
    csv_path.write_text("path,gender,age_band,speaker\n/a.wav,male,18-30,spk1\n/b.wav,female,45+,spk2\n")
    rows = read_manifest(csv_path)
    assert len(rows) == 2
    assert rows[0].gender == "male"
    assert rows[1].group == "spk2"

    args = parse_args(["--manifest", str(csv_path), "--epochs", "3"])
    assert args.epochs == 3
    assert args.manifest == csv_path


def test_train_script_rejects_bad_manifest(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("path,foo\n/a.wav,bar\n")
    with pytest.raises(ValueError):
        read_manifest(bad)
