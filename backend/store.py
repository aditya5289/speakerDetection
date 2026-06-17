"""Persistent speaker enrollment store (SQLite + numpy embeddings).

A speaker has one or more enrolled utterances. Each utterance stores its
L2-normalized embedding as a binary blob. A speaker's prototype is the mean of
its utterance embeddings (re-normalized), which is what identification and
verification compare against.
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import cosine_similarity, l2_normalize

_SCHEMA = """
CREATE TABLE IF NOT EXISTS speakers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    metadata TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS utterances (
    id TEXT PRIMARY KEY,
    speaker_id TEXT NOT NULL,
    embedding BLOB NOT NULL,
    dim INTEGER NOT NULL,
    duration REAL NOT NULL,
    source TEXT,
    created_at REAL NOT NULL,
    FOREIGN KEY(speaker_id) REFERENCES speakers(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_utt_speaker ON utterances(speaker_id);
"""


@dataclass(frozen=True)
class Speaker:
    id: str
    name: str
    metadata: str | None
    created_at: float
    num_utterances: int


@dataclass(frozen=True)
class Match:
    speaker_id: str
    name: str
    score: float


def _to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class SpeakerStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ---- speakers -------------------------------------------------------
    def create_speaker(self, name: str, metadata: str | None = None) -> str:
        speaker_id = uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO speakers (id, name, metadata, created_at) VALUES (?, ?, ?, ?)",
            (speaker_id, name, metadata, time.time()),
        )
        self._conn.commit()
        return speaker_id

    def get_or_create_speaker(self, name: str, metadata: str | None = None) -> str:
        row = self._conn.execute(
            "SELECT id FROM speakers WHERE name = ? ORDER BY created_at LIMIT 1", (name,)
        ).fetchone()
        if row is not None:
            return str(row["id"])
        return self.create_speaker(name, metadata)

    def delete_speaker(self, speaker_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM speakers WHERE id = ?", (speaker_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def list_speakers(self) -> list[Speaker]:
        rows = self._conn.execute(
            """
            SELECT s.id, s.name, s.metadata, s.created_at,
                   COUNT(u.id) AS num_utterances
            FROM speakers s
            LEFT JOIN utterances u ON u.speaker_id = s.id
            GROUP BY s.id
            ORDER BY s.created_at
            """
        ).fetchall()
        return [
            Speaker(
                id=str(r["id"]),
                name=str(r["name"]),
                metadata=r["metadata"],
                created_at=float(r["created_at"]),
                num_utterances=int(r["num_utterances"]),
            )
            for r in rows
        ]

    def get_speaker(self, speaker_id: str) -> Speaker | None:
        for s in self.list_speakers():
            if s.id == speaker_id:
                return s
        return None

    # ---- utterances -----------------------------------------------------
    def add_utterance(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        duration: float,
        source: str | None = None,
    ) -> str:
        utt_id = uuid.uuid4().hex
        vec = l2_normalize(np.asarray(embedding, dtype=np.float32))
        self._conn.execute(
            """
            INSERT INTO utterances (id, speaker_id, embedding, dim, duration, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (utt_id, speaker_id, _to_blob(vec), int(vec.shape[0]), float(duration), source, time.time()),
        )
        self._conn.commit()
        return utt_id

    def speaker_prototype(self, speaker_id: str) -> np.ndarray | None:
        rows = self._conn.execute(
            "SELECT embedding FROM utterances WHERE speaker_id = ?", (speaker_id,)
        ).fetchall()
        if not rows:
            return None
        mat = np.stack([_from_blob(r["embedding"]) for r in rows], axis=0)
        return l2_normalize(mat.mean(axis=0))

    def all_prototypes(self) -> dict[str, tuple[str, np.ndarray]]:
        """Return {speaker_id: (name, prototype_embedding)} for enrolled speakers."""
        speakers = {s.id: s.name for s in self.list_speakers()}
        out: dict[str, tuple[str, np.ndarray]] = {}
        for sid, name in speakers.items():
            proto = self.speaker_prototype(sid)
            if proto is not None:
                out[sid] = (name, proto)
        return out

    # ---- matching -------------------------------------------------------
    def identify(self, embedding: np.ndarray, top_k: int = 5) -> list[Match]:
        query = l2_normalize(np.asarray(embedding, dtype=np.float32))
        matches = [
            Match(speaker_id=sid, name=name, score=cosine_similarity(query, proto))
            for sid, (name, proto) in self.all_prototypes().items()
        ]
        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:top_k]

    def verify(self, speaker_id: str, embedding: np.ndarray) -> float | None:
        proto = self.speaker_prototype(speaker_id)
        if proto is None:
            return None
        return cosine_similarity(l2_normalize(np.asarray(embedding, dtype=np.float32)), proto)
