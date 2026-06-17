"""Pydantic response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    embedder: str
    embedding_dim: int
    sample_rate: int
    match_threshold: float
    profile_estimator: str
    profile_trained: bool


class SpeakerOut(BaseModel):
    id: str
    name: str
    metadata: str | None = None
    num_utterances: int
    created_at: float


class EnrollResponse(BaseModel):
    speaker_id: str
    name: str
    utterance_id: str
    duration_seconds: float
    num_utterances: int
    embedding_fingerprint: str


class MatchOut(BaseModel):
    speaker_id: str
    name: str
    score: float
    confidence: str


class IdentifyResponse(BaseModel):
    duration_seconds: float
    embedder: str
    matches: list[MatchOut]
    report: dict


class VerifyResponse(BaseModel):
    speaker_id: str
    name: str
    score: float
    threshold: float
    decision: str
    confidence: str


class DeleteResponse(BaseModel):
    deleted: bool
    speaker_id: str


class ProfileResponse(BaseModel):
    duration_seconds: float
    estimator: str
    is_trained: bool
    features: dict
    report: dict
