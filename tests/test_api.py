"""End-to-end API tests using FastAPI's TestClient (dummy embedder)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import app, get_store
from backend.store import SpeakerStore

from .conftest import synth_wav_bytes


@pytest.fixture()
def client():
    store = SpeakerStore(":memory:")
    app.dependency_overrides[get_store] = lambda: store
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    store.close()


def _upload(data: bytes, name: str = "clip.wav"):
    return {"file": (name, data, "audio/wav")}


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["embedding_dim"] > 0
    assert body["embedder"].startswith("dummy")


def test_enroll_and_list(client):
    data = synth_wav_bytes(freq=150.0)
    r = client.post("/api/speakers/enroll", data={"name": "Alice"}, files=_upload(data))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "Alice"
    assert body["num_utterances"] == 1
    assert len(body["embedding_fingerprint"]) == 16

    r2 = client.get("/api/speakers")
    assert r2.status_code == 200
    speakers = r2.json()
    assert len(speakers) == 1
    assert speakers[0]["name"] == "Alice"


def test_enroll_requires_name(client):
    r = client.post("/api/speakers/enroll", data={"name": "  "}, files=_upload(synth_wav_bytes()))
    assert r.status_code == 400


def test_identify_returns_report(client):
    for s in range(3):
        client.post(
            "/api/speakers/enroll", data={"name": "Alice"}, files=_upload(synth_wav_bytes(freq=140.0, seed=s))
        )
        client.post(
            "/api/speakers/enroll", data={"name": "Bob"}, files=_upload(synth_wav_bytes(freq=250.0, seed=s))
        )

    r = client.post("/api/identify", data={"top_k": 2}, files=_upload(synth_wav_bytes(freq=140.0, seed=42)))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["matches"][0]["name"] == "Alice"
    report = body["report"]
    assert report["top_match"]["name"] == "Alice"
    assert report["decision"] in {
        "likely_same_speaker",
        "inconclusive",
        "likely_different_speaker",
    }
    assert len(report["query_fingerprint"]) == 16
    assert any("decision support" in n for n in report["notes"])


def test_identify_no_speakers(client):
    r = client.post("/api/identify", files=_upload(synth_wav_bytes()))
    assert r.status_code == 200
    assert r.json()["report"]["decision"] == "no_enrolled_speakers"


def test_verify_flow(client):
    enroll = client.post(
        "/api/speakers/enroll", data={"name": "Alice"}, files=_upload(synth_wav_bytes(freq=140.0))
    )
    sid = enroll.json()["speaker_id"]

    r = client.post(
        "/api/verify", data={"speaker_id": sid}, files=_upload(synth_wav_bytes(freq=140.0, seed=7))
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["speaker_id"] == sid
    assert 0.0 <= body["score"] <= 1.0
    assert "decision" in body


def test_verify_unknown_speaker(client):
    r = client.post("/api/verify", data={"speaker_id": "nope"}, files=_upload(synth_wav_bytes()))
    assert r.status_code == 404


def test_delete_speaker(client):
    enroll = client.post(
        "/api/speakers/enroll", data={"name": "Temp"}, files=_upload(synth_wav_bytes())
    )
    sid = enroll.json()["speaker_id"]
    r = client.delete(f"/api/speakers/{sid}")
    assert r.status_code == 200
    assert r.json()["deleted"] is True
    r2 = client.delete(f"/api/speakers/{sid}")
    assert r2.status_code == 404


def test_spectrogram_png(client):
    r = client.post("/api/spectrogram", files=_upload(synth_wav_bytes(seconds=1.0)))
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_empty_upload_rejected(client):
    r = client.post("/api/speakers/enroll", data={"name": "X"}, files={"file": ("e.wav", b"", "audio/wav")})
    assert r.status_code == 400
