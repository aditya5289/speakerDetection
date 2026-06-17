"""Unit tests for audio, embeddings, and the speaker store."""

from __future__ import annotations

import numpy as np

from backend import audio as audio_utils
from backend.embeddings import DummyEmbedder, cosine_similarity, l2_normalize
from backend.store import SpeakerStore

from .conftest import synth_wav_bytes


def test_resample_changes_length():
    sr_in, sr_out = 8000, 16000
    x = np.sin(np.linspace(0, 10, sr_in)).astype(np.float32)
    y = audio_utils.resample(x, sr_in, sr_out)
    assert abs(len(y) - 2 * len(x)) <= 2


def test_load_audio_wav_roundtrip():
    data = synth_wav_bytes(seconds=1.0, sample_rate=22050)
    wav = audio_utils.load_audio(data, target_sr=16000)
    assert wav.sample_rate == 16000
    assert 0.9 < wav.duration_seconds < 1.1
    assert np.max(np.abs(wav.samples)) <= 1.0 + 1e-5


def test_dummy_embedder_is_normalized_and_deterministic():
    emb = DummyEmbedder()
    wav = audio_utils.load_audio(synth_wav_bytes(freq=150.0), 16000)
    v1 = emb.embed(wav.samples, 16000)
    v2 = emb.embed(wav.samples, 16000)
    assert v1.shape == (emb.dim,)
    assert np.allclose(v1, v2)
    assert abs(np.linalg.norm(v1) - 1.0) < 1e-4


def test_dummy_embedder_separates_speakers():
    emb = DummyEmbedder()
    a = emb.embed(audio_utils.load_audio(synth_wav_bytes(freq=130.0, seed=1), 16000).samples, 16000)
    a2 = emb.embed(audio_utils.load_audio(synth_wav_bytes(freq=130.0, seed=2), 16000).samples, 16000)
    b = emb.embed(
        audio_utils.load_audio(synth_wav_bytes(freq=260.0, harmonics=(1.0, 0.2, 0.7), seed=1), 16000).samples,
        16000,
    )
    same = cosine_similarity(a, a2)
    diff = cosine_similarity(a, b)
    assert same > diff


def test_l2_normalize_zero_vector():
    z = np.zeros(8, dtype=np.float32)
    assert np.allclose(l2_normalize(z), z)


def test_store_enroll_identify_verify():
    store = SpeakerStore(":memory:")
    emb = DummyEmbedder()

    def embed(freq, seed):
        wav = audio_utils.load_audio(synth_wav_bytes(freq=freq, seed=seed), 16000)
        return emb.embed(wav.samples, 16000), wav.duration_seconds

    a_id = store.create_speaker("Alice")
    b_id = store.create_speaker("Bob")
    for s in range(3):
        v, d = embed(140.0, s)
        store.add_utterance(a_id, v, d)
        v, d = embed(250.0, s)
        store.add_utterance(b_id, v, d)

    query, _ = embed(140.0, 99)
    matches = store.identify(query, top_k=2)
    assert matches[0].name == "Alice"
    assert matches[0].score >= matches[1].score

    score_same = store.verify(a_id, query)
    score_cross = store.verify(b_id, query)
    assert score_same > score_cross


def test_store_delete_and_prototype_none():
    store = SpeakerStore(":memory:")
    sid = store.create_speaker("Solo")
    assert store.speaker_prototype(sid) is None  # no utterances yet
    assert store.verify(sid, np.ones(512, dtype=np.float32)) is None
    assert store.delete_speaker(sid) is True
    assert store.delete_speaker(sid) is False


def test_get_or_create_speaker_dedups():
    store = SpeakerStore(":memory:")
    first = store.get_or_create_speaker("Same Name")
    second = store.get_or_create_speaker("Same Name")
    assert first == second
    assert len(store.list_speakers()) == 1
