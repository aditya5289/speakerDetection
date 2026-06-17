"""FastAPI application for audio-forensics speaker profile identification.

Endpoints
---------
GET  /api/health                  service + model status
GET  /api/speakers                list enrolled speakers
POST /api/speakers/enroll         enroll an utterance for a speaker (multipart)
DELETE /api/speakers/{id}         delete a speaker and its utterances
POST /api/identify                1:N identification + forensic report
POST /api/verify                  1:1 verification against a speaker
POST /api/profile                 acoustic speaker-profile (gender/age) report
POST /api/spectrogram             render a spectrogram PNG for an upload
"""

from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import audio as audio_utils
from .config import Settings, get_settings
from .embeddings import Embedder, fingerprint, get_embedder
from .models import (
    DeleteResponse,
    EnrollResponse,
    HealthResponse,
    IdentifyResponse,
    MatchOut,
    ProfileResponse,
    SpeakerOut,
    VerifyResponse,
)
from .profile import ProfileEstimator, extract_features, get_profile_estimator
from .profile_report import build_profile_report
from .report import _confidence_band, _interpretation, build_report
from .store import SpeakerStore
from .viz import render_spectrogram_png

app = FastAPI(
    title="Audio Forensics — Speaker Profile Identification",
    version="0.1.0",
    description=(
        "Self-supervised (WavLM) speaker embeddings for forensic speaker "
        "enrollment, identification, and verification."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_store: SpeakerStore | None = None


def get_store() -> SpeakerStore:
    global _store
    if _store is None:
        _store = SpeakerStore(get_settings().db_path)
    return _store


def _embedder_dep() -> Embedder:
    return get_embedder(get_settings())


def _profile_dep() -> ProfileEstimator:
    return get_profile_estimator(get_settings())


async def _read_upload(file: UploadFile, settings: Settings) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Audio file too large.")
    return data


def _decode(data: bytes, settings: Settings) -> audio_utils.Waveform:
    try:
        return audio_utils.load_audio(data, settings.target_sample_rate)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not decode audio: {exc}") from exc


@app.get("/api/health", response_model=HealthResponse)
def health(
    settings: Settings = Depends(get_settings),
    embedder: Embedder = Depends(_embedder_dep),
    estimator: ProfileEstimator = Depends(_profile_dep),
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        embedder=embedder.name,
        embedding_dim=embedder.dim,
        sample_rate=settings.target_sample_rate,
        match_threshold=settings.match_threshold,
        profile_estimator=estimator.name,
        profile_trained=estimator.is_trained,
    )


@app.get("/api/speakers", response_model=list[SpeakerOut])
def list_speakers(store: SpeakerStore = Depends(get_store)) -> list[SpeakerOut]:
    return [
        SpeakerOut(
            id=s.id,
            name=s.name,
            metadata=s.metadata,
            num_utterances=s.num_utterances,
            created_at=s.created_at,
        )
        for s in store.list_speakers()
    ]


@app.post("/api/speakers/enroll", response_model=EnrollResponse)
async def enroll(
    name: str = Form(...),
    metadata: str | None = Form(None),
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    store: SpeakerStore = Depends(get_store),
    embedder: Embedder = Depends(_embedder_dep),
) -> EnrollResponse:
    if not name.strip():
        raise HTTPException(status_code=400, detail="Speaker name is required.")
    data = await _read_upload(file, settings)
    wav = _decode(data, settings)
    samples = audio_utils.trim_silence(wav.samples, wav.sample_rate)
    if len(samples) < settings.target_sample_rate // 2:
        raise HTTPException(status_code=422, detail="Audio too short after silence trimming (need >= 0.5s).")
    emb = embedder.embed(samples, wav.sample_rate)
    speaker_id = store.get_or_create_speaker(name.strip(), metadata)
    utt_id = store.add_utterance(speaker_id, emb, wav.duration_seconds, source=file.filename)
    speaker = store.get_speaker(speaker_id)
    return EnrollResponse(
        speaker_id=speaker_id,
        name=name.strip(),
        utterance_id=utt_id,
        duration_seconds=round(wav.duration_seconds, 3),
        num_utterances=speaker.num_utterances if speaker else 1,
        embedding_fingerprint=fingerprint(emb),
    )


@app.delete("/api/speakers/{speaker_id}", response_model=DeleteResponse)
def delete_speaker(speaker_id: str, store: SpeakerStore = Depends(get_store)) -> DeleteResponse:
    deleted = store.delete_speaker(speaker_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Speaker not found.")
    return DeleteResponse(deleted=True, speaker_id=speaker_id)


@app.post("/api/identify", response_model=IdentifyResponse)
async def identify(
    file: UploadFile = File(...),
    top_k: int = Form(5),
    settings: Settings = Depends(get_settings),
    store: SpeakerStore = Depends(get_store),
    embedder: Embedder = Depends(_embedder_dep),
) -> IdentifyResponse:
    data = await _read_upload(file, settings)
    wav = _decode(data, settings)
    samples = audio_utils.trim_silence(wav.samples, wav.sample_rate)
    emb = embedder.embed(samples, wav.sample_rate)
    matches = store.identify(emb, top_k=max(1, min(top_k, 50)))
    report = build_report(
        embedding=emb,
        matches=matches,
        embedder_name=embedder.name,
        sample_rate=wav.sample_rate,
        duration_seconds=wav.duration_seconds,
        threshold=settings.match_threshold,
    )
    return IdentifyResponse(
        duration_seconds=round(wav.duration_seconds, 3),
        embedder=embedder.name,
        matches=[
            MatchOut(
                speaker_id=m.speaker_id,
                name=m.name,
                score=round(float(m.score), 4),
                confidence=_confidence_band(float(m.score)),
            )
            for m in matches
        ],
        report=report.to_dict(),
    )


@app.post("/api/verify", response_model=VerifyResponse)
async def verify(
    speaker_id: str = Form(...),
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    store: SpeakerStore = Depends(get_store),
    embedder: Embedder = Depends(_embedder_dep),
) -> VerifyResponse:
    speaker = store.get_speaker(speaker_id)
    if speaker is None:
        raise HTTPException(status_code=404, detail="Speaker not found.")
    data = await _read_upload(file, settings)
    wav = _decode(data, settings)
    samples = audio_utils.trim_silence(wav.samples, wav.sample_rate)
    emb = embedder.embed(samples, wav.sample_rate)
    score = store.verify(speaker_id, emb)
    if score is None:
        raise HTTPException(status_code=409, detail="Speaker has no enrolled utterances.")
    return VerifyResponse(
        speaker_id=speaker_id,
        name=speaker.name,
        score=round(float(score), 4),
        threshold=settings.match_threshold,
        decision=_interpretation(float(score), settings.match_threshold),
        confidence=_confidence_band(float(score)),
    )


@app.post("/api/profile", response_model=ProfileResponse)
async def profile(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    embedder: Embedder = Depends(_embedder_dep),
    estimator: ProfileEstimator = Depends(_profile_dep),
) -> ProfileResponse:
    data = await _read_upload(file, settings)
    wav = _decode(data, settings)
    samples = audio_utils.trim_silence(wav.samples, wav.sample_rate)
    features = extract_features(samples, wav.sample_rate)
    prediction = estimator.predict(features, samples, wav.sample_rate)
    emb = embedder.embed(samples, wav.sample_rate)
    report = build_profile_report(
        features=features,
        prediction=prediction,
        estimator_name=estimator.name,
        is_trained=estimator.is_trained,
        sample_rate=wav.sample_rate,
        duration_seconds=wav.duration_seconds,
        fingerprint=fingerprint(emb),
    )
    return ProfileResponse(
        duration_seconds=round(wav.duration_seconds, 3),
        estimator=estimator.name,
        is_trained=estimator.is_trained,
        features=features.to_dict(),
        report=report.to_dict(),
    )


@app.post("/api/spectrogram")
async def spectrogram(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> Response:
    data = await _read_upload(file, settings)
    wav = _decode(data, settings)
    png = render_spectrogram_png(wav.samples, wav.sample_rate)
    return Response(content=png, media_type="image/png")


# Serve the static frontend (mounted last so /api/* takes precedence).
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if _FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
