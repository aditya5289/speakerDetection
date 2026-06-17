"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Application settings.

    The embedder backend defaults to ``wavlm`` (the real self-supervised model).
    Set ``EMBEDDER_BACKEND=dummy`` to use a lightweight deterministic embedder
    that needs no model download — used for tests, CI, and offline demos.
    """

    embedder_backend: str
    wavlm_model: str
    xlsr_model: str
    profile_backend: str
    profile_model_dir: str | None
    target_sample_rate: int
    data_dir: Path
    db_path: Path
    match_threshold: float
    max_upload_bytes: int

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = Path(os.environ.get("AF_DATA_DIR", "data")).resolve()
        data_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            embedder_backend=os.environ.get("EMBEDDER_BACKEND", "wavlm").strip().lower(),
            wavlm_model=os.environ.get("WAVLM_MODEL", "microsoft/wavlm-base-plus-sv"),
            xlsr_model=os.environ.get("XLSR_MODEL", "facebook/wav2vec2-xls-r-300m"),
            profile_backend=os.environ.get("PROFILE_BACKEND", "heuristic").strip().lower(),
            profile_model_dir=os.environ.get("PROFILE_MODEL_DIR") or None,
            target_sample_rate=int(os.environ.get("AF_SAMPLE_RATE", "16000")),
            data_dir=data_dir,
            db_path=Path(os.environ.get("AF_DB_PATH", str(data_dir / "speakers.db"))),
            match_threshold=float(os.environ.get("AF_MATCH_THRESHOLD", "0.86")),
            max_upload_bytes=int(os.environ.get("AF_MAX_UPLOAD_BYTES", str(50 * 1024 * 1024))),
        )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
    return _settings
