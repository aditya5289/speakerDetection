"""Waveform and spectrogram rendering for forensic inspection."""

from __future__ import annotations

import io

import numpy as np
from scipy.signal import spectrogram


def compute_spectrogram_db(
    samples: np.ndarray, sample_rate: int, nperseg: int = 400, noverlap: int = 240
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(samples) < nperseg:
        samples = np.pad(samples, (0, nperseg - len(samples)))
    freqs, times, sxx = spectrogram(
        np.asarray(samples, dtype=np.float64),
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="spectrum",
        mode="magnitude",
    )
    sxx_db = 20.0 * np.log10(sxx + 1e-8)
    return freqs, times, sxx_db


def render_spectrogram_png(samples: np.ndarray, sample_rate: int) -> bytes:
    """Render a spectrogram + waveform as PNG bytes (matplotlib, Agg backend)."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    freqs, times, sxx_db = compute_spectrogram_db(samples, sample_rate)
    fig, (ax_wave, ax_spec) = plt.subplots(
        2, 1, figsize=(8, 5), gridspec_kw={"height_ratios": [1, 3]}, constrained_layout=True
    )

    t_axis = np.arange(len(samples)) / float(sample_rate or 1)
    ax_wave.plot(t_axis, samples, linewidth=0.5, color="#1f77b4")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_xlim(0, t_axis[-1] if len(t_axis) else 1)
    ax_wave.set_title("Waveform")

    mesh = ax_spec.pcolormesh(times, freqs, sxx_db, shading="auto", cmap="magma")
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_xlabel("Time (s)")
    ax_spec.set_title("Spectrogram (dB)")
    fig.colorbar(mesh, ax=ax_spec, label="dB")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()
