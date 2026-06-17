"""Audio loading and preprocessing utilities.

Decoding uses ``soundfile`` for common formats (wav/flac/ogg) and falls back to
``ffmpeg`` for browser recordings (webm/opus, m4a, mp3). All audio is converted
to mono float32 at the configured target sample rate.
"""

from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@dataclass(frozen=True)
class Waveform:
    samples: np.ndarray  # 1-D float32, mono
    sample_rate: int

    @property
    def duration_seconds(self) -> float:
        return float(len(self.samples)) / float(self.sample_rate) if self.sample_rate else 0.0


def _to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples
    return samples.mean(axis=1)


def _decode_with_soundfile(data: bytes) -> tuple[np.ndarray, int]:
    with sf.SoundFile(io.BytesIO(data)) as f:
        samples = f.read(dtype="float32", always_2d=False)
        return _to_mono(np.asarray(samples, dtype=np.float32)), int(f.samplerate)


def _decode_with_ffmpeg(data: bytes, target_sr: int) -> tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "Could not decode audio with soundfile and ffmpeg is not installed. "
            "Install ffmpeg to support compressed/browser audio formats."
        )
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-f", "f32le", "-ac", "1", "-ar", str(target_sr),
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg failed to decode audio: {proc.stderr.decode(errors='replace')[:500]}")
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return samples, target_sr


def resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    g = np.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    out = resample_poly(samples, up, down)
    return np.asarray(out, dtype=np.float32)


def peak_normalize(samples: np.ndarray) -> np.ndarray:
    if len(samples) == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-9:
        return samples
    return (samples / peak).astype(np.float32)


def load_audio(data: bytes, target_sr: int, normalize: bool = True) -> Waveform:
    """Decode arbitrary audio bytes into a mono waveform at ``target_sr``."""
    try:
        samples, sr = _decode_with_soundfile(data)
    except Exception:
        samples, sr = _decode_with_ffmpeg(data, target_sr)
    samples = resample(samples, sr, target_sr)
    if normalize:
        samples = peak_normalize(samples)
    return Waveform(samples=samples.astype(np.float32, copy=False), sample_rate=target_sr)


def trim_silence(samples: np.ndarray, sample_rate: int, top_db: float = 30.0) -> np.ndarray:
    """Remove leading/trailing low-energy frames using a simple RMS gate."""
    if len(samples) == 0:
        return samples
    frame = max(1, int(0.02 * sample_rate))
    hop = frame
    n_frames = max(1, (len(samples) - frame) // hop + 1)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = samples[i * hop : i * hop + frame]
        rms[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
    if not np.any(rms > 0):
        return samples
    ref = float(np.max(rms))
    threshold = ref * (10.0 ** (-top_db / 20.0))
    voiced = np.where(rms >= threshold)[0]
    if len(voiced) == 0:
        return samples
    start = int(voiced[0]) * hop
    end = min(len(samples), (int(voiced[-1]) + 1) * hop + frame)
    return samples[start:end]
