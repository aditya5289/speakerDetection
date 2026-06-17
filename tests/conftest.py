"""Shared test fixtures and synthetic audio helpers."""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("EMBEDDER_BACKEND", "dummy")


def synth_wav_bytes(
    freq: float = 180.0,
    seconds: float = 2.0,
    sample_rate: int = 16000,
    seed: int = 0,
    harmonics: tuple[float, ...] = (1.0, 0.5, 0.25),
) -> bytes:
    """Generate a deterministic harmonic tone as in-memory WAV bytes.

    Different ``freq``/``harmonics`` approximate different "speakers"; the same
    settings with different ``seed`` approximate the same speaker across takes.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    sig = np.zeros_like(t)
    for i, amp in enumerate(harmonics, start=1):
        sig += amp * np.sin(2 * np.pi * freq * i * t)
    # light amplitude modulation + noise to mimic natural variation
    sig *= 1.0 + 0.05 * np.sin(2 * np.pi * 3.0 * t)
    sig += 0.01 * rng.standard_normal(len(t))
    sig = sig / np.max(np.abs(sig))
    buf = io.BytesIO()
    sf.write(buf, sig.astype(np.float32), sample_rate, format="WAV")
    return buf.getvalue()


@pytest.fixture()
def speaker_a_takes() -> list[bytes]:
    return [synth_wav_bytes(freq=140.0, seed=s) for s in range(3)]


@pytest.fixture()
def speaker_b_takes() -> list[bytes]:
    return [synth_wav_bytes(freq=240.0, harmonics=(1.0, 0.3, 0.6, 0.2), seed=s) for s in range(3)]
