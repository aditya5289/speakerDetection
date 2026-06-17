"""Speaker embedding extractors.

Two backends are provided:

* ``wavlm`` — uses ``microsoft/wavlm-base-plus-sv`` (WavLM fine-tuned for
  speaker verification) from HuggingFace Transformers as a frozen feature
  extractor. Produces a 512-d speaker embedding. Runs on CPU; uses GPU if
  available. This is the recommended, state-of-the-art default.
* ``dummy`` — a lightweight, deterministic embedder built from log-mel
  spectral statistics. Needs no model download, so it is used for tests, CI,
  and offline demos. Similar audio yields similar embeddings.

Both return L2-normalized float32 vectors so cosine similarity reduces to a
dot product.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np

from .config import Settings


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


class Embedder(ABC):
    dim: int
    name: str

    @abstractmethod
    def embed(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """Return an L2-normalized speaker embedding for a mono waveform."""


class DummyEmbedder(Embedder):
    """Deterministic spectral-statistics embedder (no external model)."""

    def __init__(self, dim: int = 512, n_mels: int = 64) -> None:
        self.dim = dim
        self.name = "dummy-melstats"
        self._n_mels = n_mels
        self._proj_seed = 1234

    def _mel_features(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        if len(samples) < 512:
            samples = np.pad(samples, (0, 512 - len(samples)))
        frame = 400
        hop = 160
        window = np.hanning(frame).astype(np.float32)
        n_frames = max(1, (len(samples) - frame) // hop + 1)
        spec = np.empty((n_frames, frame // 2 + 1), dtype=np.float32)
        for i in range(n_frames):
            seg = samples[i * hop : i * hop + frame]
            if len(seg) < frame:
                seg = np.pad(seg, (0, frame - len(seg)))
            mag = np.abs(np.fft.rfft(seg * window))
            spec[i] = mag
        # Triangular-ish mel pooling via simple banding on the power spectrum.
        power = spec**2
        bands = np.array_split(power, self._n_mels, axis=1)
        mel = np.stack([b.mean(axis=1) for b in bands], axis=1)  # (frames, n_mels)
        logmel = np.log(mel + 1e-6)
        mean = logmel.mean(axis=0)
        std = logmel.std(axis=0)
        return np.concatenate([mean, std]).astype(np.float32)  # (2*n_mels,)

    def _projection(self, in_dim: int) -> np.ndarray:
        rng = np.random.default_rng(self._proj_seed)
        return rng.standard_normal((in_dim, self.dim)).astype(np.float32)

    def embed(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        feats = self._mel_features(np.asarray(samples, dtype=np.float32), sample_rate)
        proj = self._projection(feats.shape[0])
        vec = np.tanh(feats @ proj)
        return l2_normalize(vec)


class WavLMEmbedder(Embedder):
    """Frozen WavLM speaker-verification embedder (HuggingFace Transformers)."""

    def __init__(self, model_name: str) -> None:
        import torch  # noqa: PLC0415  (lazy: heavy optional dependency)
        from transformers import (  # noqa: PLC0415
            AutoFeatureExtractor,
            WavLMForXVector,
        )

        self._torch = torch
        self.name = f"wavlm:{model_name}"
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self._model = WavLMForXVector.from_pretrained(model_name).to(self._device)
        self._model.eval()
        self.dim = int(getattr(self._model.config, "xvector_output_dim", 512))

    def embed(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        torch = self._torch
        inputs = self._feature_extractor(
            [np.asarray(samples, dtype=np.float32)],
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self._model(**inputs)
        emb = out.embeddings.squeeze(0).cpu().numpy().astype(np.float32)
        return l2_normalize(emb)


_embedder: Embedder | None = None


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder_backend == "dummy":
        return DummyEmbedder()
    if settings.embedder_backend == "wavlm":
        try:
            return WavLMEmbedder(settings.wavlm_model)
        except Exception as exc:  # pragma: no cover - depends on optional deps
            raise RuntimeError(
                "Failed to load the WavLM backend. Install torch + transformers, "
                "or set EMBEDDER_BACKEND=dummy to run without model downloads. "
                f"Original error: {exc}"
            ) from exc
    raise ValueError(f"Unknown EMBEDDER_BACKEND: {settings.embedder_backend!r}")


def get_embedder(settings: Settings) -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = build_embedder(settings)
    return _embedder


def reset_embedder() -> None:
    """Testing helper to clear the cached embedder."""
    global _embedder
    _embedder = None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for (optionally) non-normalized vectors."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def fingerprint(vec: np.ndarray) -> str:
    """Short stable hash of an embedding, handy for forensic provenance."""
    return hashlib.sha256(np.asarray(vec, dtype=np.float32).tobytes()).hexdigest()[:16]
