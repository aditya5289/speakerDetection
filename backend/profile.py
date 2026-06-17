"""Acoustic speaker-profile estimation.

This module produces an *acoustic screening* profile for a single clip:

* Real DSP measurements computed on CPU (no model needed): fundamental
  frequency (F0), pitch variability, jitter, harmonics-to-noise ratio (HNR),
  the first three formants (F1/F2/F3) via LPC, spectral centroid, syllable
  rate, and voiced fraction.
* A pluggable :class:`ProfileEstimator` that turns those features into gender
  and age-band probabilities. Two backends are provided:

  - ``heuristic`` (default): a transparent, deterministic mapping from the
    acoustic features. It is a *screening baseline*, not a trained model, and
    its confidence numbers are clearly labelled as such.
  - ``cnn``: loads a multi-task CNN trained offline (see
    ``scripts/train_profile_cnn.py``) and its reference cross-validation
    metrics. Selected via ``PROFILE_BACKEND=cnn``.

Nothing here claims voice *identification*; population attributes overlap
heavily between individuals and should be read as indicative only.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import Settings

GENDER_LABELS = ("male", "female")
AGE_LABELS = ("18-30", "30-45", "45+")

_MIN_F0 = 70.0
_MAX_F0 = 400.0


# --------------------------------------------------------------------------- #
# DSP feature extraction
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AcousticFeatures:
    f0_median_hz: float
    f0_std_semitones: float
    jitter_percent: float
    hnr_db: float
    f1_hz: float
    f2_hz: float
    f3_hz: float
    spectral_centroid_hz: float
    syllable_rate_hz: float
    voiced_fraction: float

    def to_dict(self) -> dict:
        return asdict(self)


def _frame(samples: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if len(samples) < frame:
        samples = np.pad(samples, (0, frame - len(samples)))
    n = 1 + (len(samples) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return samples[idx]


def _autocorr(frame_windowed: np.ndarray) -> np.ndarray:
    n = len(frame_windowed)
    spec = np.fft.rfft(frame_windowed, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    return ac.astype(np.float64)


def _levinson(r: np.ndarray, order: int) -> np.ndarray | None:
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    if e <= 0:
        return None
    for i in range(1, order + 1):
        acc = float(r[i])
        for j in range(1, i):
            acc += a[j] * float(r[i - j])
        k = -acc / e
        new = a.copy()
        for j in range(1, i):
            new[j] = a[j] + k * a[i - j]
        new[i] = k
        a = new
        e *= 1.0 - k * k
        if e <= 0:
            break
    return a


def _formants_from_frame(frame_windowed: np.ndarray, sample_rate: int, order: int) -> list[float]:
    ac = _autocorr(frame_windowed)
    if ac[0] <= 0:
        return []
    a = _levinson(ac[: order + 1], order)
    if a is None:
        return []
    roots = np.roots(a)
    roots = roots[np.imag(roots) >= 0.01]
    if roots.size == 0:
        return []
    angles = np.arctan2(np.imag(roots), np.real(roots))
    freqs = angles * (sample_rate / (2.0 * math.pi))
    bandwidths = -0.5 * (sample_rate / (2.0 * math.pi)) * np.log(np.abs(roots) + 1e-12)
    keep = (freqs > 90.0) & (freqs < sample_rate / 2.0 - 100.0) & (bandwidths < 400.0)
    return sorted(float(f) for f in freqs[keep])


def extract_features(samples: np.ndarray, sample_rate: int) -> AcousticFeatures:
    """Compute acoustic features from a mono waveform."""
    samples = np.asarray(samples, dtype=np.float64)
    if len(samples) < int(0.05 * sample_rate):
        return AcousticFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    frame = int(0.025 * sample_rate)
    hop = int(0.010 * sample_rate)
    window = np.hanning(frame)
    frames = _frame(samples, frame, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    max_rms = float(np.max(rms)) if rms.size else 0.0
    voiced_gate = 0.1 * max_rms

    min_lag = int(sample_rate / _MAX_F0)
    max_lag = int(sample_rate / _MIN_F0)

    # Pre-emphasis improves LPC formant estimation.
    pre = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])
    pre_frames = _frame(pre, frame, hop)
    lpc_order = 2 + sample_rate // 1000

    f0_hz: list[float] = []
    periods_s: list[float] = []
    hnr_vals: list[float] = []
    f1s: list[float] = []
    f2s: list[float] = []
    f3s: list[float] = []
    voiced_flags: list[bool] = []

    for i in range(frames.shape[0]):
        seg = frames[i] * window
        ac = _autocorr(seg)
        r0 = ac[0]
        is_voiced = False
        if r0 > 1e-9 and rms[i] > voiced_gate and max_lag < len(ac):
            search = ac[min_lag : max_lag + 1]
            if search.size:
                lag = int(np.argmax(search)) + min_lag
                r_peak = float(ac[lag] / r0)
                if r_peak > 0.3 and lag > 0:
                    is_voiced = True
                    f0 = sample_rate / lag
                    f0_hz.append(f0)
                    periods_s.append(1.0 / f0)
                    r_clip = min(max(r_peak, 1e-4), 1.0 - 1e-4)
                    hnr_vals.append(10.0 * math.log10(r_clip / (1.0 - r_clip)))
                    formants = _formants_from_frame(pre_frames[i] * window, sample_rate, lpc_order)
                    if len(formants) >= 1:
                        f1s.append(formants[0])
                    if len(formants) >= 2:
                        f2s.append(formants[1])
                    if len(formants) >= 3:
                        f3s.append(formants[2])
        voiced_flags.append(is_voiced)

    # Jitter from consecutive voiced periods.
    jitter = 0.0
    if len(periods_s) >= 2:
        p = np.asarray(periods_s)
        diffs = np.abs(np.diff(p))
        mean_p = float(np.mean(p))
        if mean_p > 0:
            jitter = float(np.mean(diffs) / mean_p) * 100.0

    f0_median = float(np.median(f0_hz)) if f0_hz else 0.0
    f0_std_st = 0.0
    if len(f0_hz) >= 2 and f0_median > 0:
        semitones = 12.0 * np.log2(np.asarray(f0_hz) / f0_median)
        f0_std_st = float(np.std(semitones))

    # Spectral centroid over energetic frames.
    freqs = np.fft.rfftfreq(frame, d=1.0 / sample_rate)
    centroids: list[float] = []
    for i in range(frames.shape[0]):
        if rms[i] <= voiced_gate:
            continue
        mag = np.abs(np.fft.rfft(frames[i] * window))
        total = float(np.sum(mag))
        if total > 0:
            centroids.append(float(np.sum(freqs * mag) / total))
    centroid = float(np.mean(centroids)) if centroids else 0.0

    syllable_rate = _syllable_rate(rms, hop, sample_rate)
    voiced_fraction = float(np.mean(voiced_flags)) if voiced_flags else 0.0

    return AcousticFeatures(
        f0_median_hz=round(f0_median, 1),
        f0_std_semitones=round(f0_std_st, 2),
        jitter_percent=round(jitter, 2),
        hnr_db=round(float(np.mean(hnr_vals)) if hnr_vals else 0.0, 1),
        f1_hz=round(float(np.median(f1s)) if f1s else 0.0, 0),
        f2_hz=round(float(np.median(f2s)) if f2s else 0.0, 0),
        f3_hz=round(float(np.median(f3s)) if f3s else 0.0, 0),
        spectral_centroid_hz=round(centroid, 0),
        syllable_rate_hz=round(syllable_rate, 1),
        voiced_fraction=round(voiced_fraction, 3),
    )


def _syllable_rate(rms: np.ndarray, hop: int, sample_rate: int) -> float:
    if rms.size < 3:
        return 0.0
    # Smooth the energy envelope over ~50 ms.
    win = max(1, int(0.05 * sample_rate / hop))
    kernel = np.ones(win) / win
    env = np.convolve(rms, kernel, mode="same")
    thr = float(np.mean(env))
    min_dist = max(1, int(0.10 * sample_rate / hop))  # >= 100 ms apart
    peaks: list[int] = []
    for i in range(1, len(env) - 1):
        is_peak = env[i] > env[i - 1] and env[i] >= env[i + 1] and env[i] > thr
        if is_peak and (not peaks or (i - peaks[-1]) >= min_dist):
            peaks.append(i)
    duration = len(rms) * hop / sample_rate
    return len(peaks) / duration if duration > 0 else 0.0


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
def _softmax(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr - np.max(arr)
    exp = np.exp(arr)
    return list(exp / np.sum(exp))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class ProfilePrediction:
    gender_probs: dict[str, float]
    age_probs: dict[str, float]
    metrics: list[dict] | None  # reference cross-validation metrics, if trained


class ProfileEstimator(ABC):
    name: str
    is_trained: bool

    @abstractmethod
    def predict(
        self, features: AcousticFeatures, samples: np.ndarray, sample_rate: int
    ) -> ProfilePrediction:
        """Return gender + age-band probabilities for a clip."""


class HeuristicProfileEstimator(ProfileEstimator):
    """Transparent acoustic-screening baseline (deterministic, no training)."""

    def __init__(self) -> None:
        self.name = "heuristic-acoustic"
        self.is_trained = False

    def predict(
        self, features: AcousticFeatures, samples: np.ndarray, sample_rate: int
    ) -> ProfilePrediction:
        f0 = features.f0_median_hz
        # Gender: F0 dominates, lightly informed by formants (higher in females).
        if f0 <= 0:
            p_female = 0.5
        else:
            z = (f0 - 165.0) / 20.0
            if features.f1_hz > 0:
                z += 0.2 * ((features.f1_hz - 500.0) / 150.0)
            if features.f3_hz > 0:
                z += 0.2 * ((features.f3_hz - 2650.0) / 350.0)
            p_female = _sigmoid(z)
        gender_probs = {"male": round(1.0 - p_female, 3), "female": round(p_female, 3)}

        # Age: an "aging index" from voice-quality cues (rougher/breathier ->
        # older). This is a weak, overlapping signal -> kept deliberately soft.
        jitter_n = min(max(features.jitter_percent / 4.0, 0.0), 1.5)
        hnr_n = min(max((20.0 - features.hnr_db) / 20.0, 0.0), 1.5)
        std_n = min(max(features.f0_std_semitones / 4.0, 0.0), 1.5)
        aging = 0.45 * jitter_n + 0.4 * hnr_n + 0.15 * std_n  # ~0..1.5
        centers = {"18-30": 0.25, "30-45": 0.6, "45+": 1.0}
        scores = [-((aging - centers[label]) ** 2) / 0.10 for label in AGE_LABELS]
        age_vals = _softmax(scores)
        age_probs = {label: round(float(p), 3) for label, p in zip(AGE_LABELS, age_vals, strict=False)}
        return ProfilePrediction(gender_probs=gender_probs, age_probs=age_probs, metrics=None)


class CNNProfileEstimator(ProfileEstimator):
    """Loads a multi-task CNN trained by ``scripts/train_profile_cnn.py``."""

    def __init__(self, model_dir: str) -> None:
        import torch  # noqa: PLC0415  (lazy: heavy optional dependency)

        self._torch = torch
        self.name = f"cnn:{Path(model_dir).name}"
        self.is_trained = True
        path = Path(model_dir)
        self._labels = json.loads((path / "labels.json").read_text())
        metrics_file = path / "metrics.json"
        self._metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = torch.jit.load(str(path / "model.pt"), map_location=self._device)
        self._model.eval()

    def _logmel(self, samples: np.ndarray, sample_rate: int):
        import torch  # noqa: PLC0415
        import torchaudio  # noqa: PLC0415

        wav = torch.tensor(np.asarray(samples, dtype=np.float32)).unsqueeze(0)
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=400, hop_length=160, n_mels=64
        )(wav)
        return torch.log(mel + 1e-6).unsqueeze(0).to(self._device)

    def predict(
        self, features: AcousticFeatures, samples: np.ndarray, sample_rate: int
    ) -> ProfilePrediction:
        torch = self._torch
        with torch.no_grad():
            feat = self._logmel(samples, sample_rate)
            gender_logits, age_logits = self._model(feat)
            gp = torch.softmax(gender_logits.squeeze(0), dim=-1).cpu().numpy()
            ap = torch.softmax(age_logits.squeeze(0), dim=-1).cpu().numpy()
        gender_probs = {lbl: round(float(p), 3) for lbl, p in zip(self._labels["gender"], gp, strict=False)}
        age_probs = {lbl: round(float(p), 3) for lbl, p in zip(self._labels["age"], ap, strict=False)}
        return ProfilePrediction(gender_probs=gender_probs, age_probs=age_probs, metrics=self._metrics)


_estimator: ProfileEstimator | None = None


def build_profile_estimator(settings: Settings) -> ProfileEstimator:
    if settings.profile_backend == "heuristic":
        return HeuristicProfileEstimator()
    if settings.profile_backend == "cnn":
        if not settings.profile_model_dir:
            raise RuntimeError("PROFILE_BACKEND=cnn requires PROFILE_MODEL_DIR to be set.")
        try:
            return CNNProfileEstimator(settings.profile_model_dir)
        except Exception as exc:  # pragma: no cover - depends on optional deps/files
            raise RuntimeError(
                "Failed to load the CNN profile backend. Train a model with "
                "scripts/train_profile_cnn.py and point PROFILE_MODEL_DIR at it, "
                f"or use PROFILE_BACKEND=heuristic. Original error: {exc}"
            ) from exc
    raise ValueError(f"Unknown PROFILE_BACKEND: {settings.profile_backend!r}")


def get_profile_estimator(settings: Settings) -> ProfileEstimator:
    global _estimator
    if _estimator is None:
        _estimator = build_profile_estimator(settings)
    return _estimator


def reset_profile_estimator() -> None:
    """Testing helper to clear the cached estimator."""
    global _estimator
    _estimator = None
