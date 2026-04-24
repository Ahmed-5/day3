"""Encrypted SQLite progress store.

Design:
* One ``.db.enc`` file on disk.  At open time we decrypt it to a temp SQLite
  file under ``$TMPDIR`` with ``0600`` perms (best-effort on Windows), work on
  it, and re-encrypt on ``close()``.
* Encryption is AES-GCM via ``cryptography``.  The key is derived from a
  passphrase (community-centre tablet PIN, facilitator's choice) using
  PBKDF2-HMAC-SHA256 with 200k iterations and a random 16-byte salt stored in
  the header.
* Multi-learner: one row per learner, mastery state is a JSON blob.
* Degrades gracefully: if no db file exists we bootstrap a new one; if the
  passphrase is wrong we raise ``BadPassphraseError`` instead of corrupting
  the existing file.

This is a pragmatic store — SQLCipher would be stronger but ships a C build
that busts our 75 MB budget; AES-GCM-wrapped SQLite is the usual fallback on
disk-constrained edge devices.
"""
from __future__ import annotations

import json
import os
import secrets
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Iterator

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class BadPassphraseError(Exception):
    pass


HEADER_MAGIC = b"MTUT01"
PBKDF2_ITER = 200_000


def _derive_key(passphrase: str, salt: bytes) -> bytes:
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=PBKDF2_ITER,
    )
    return kdf.derive(passphrase.encode("utf-8"))


def encrypt_bytes(plaintext: bytes, passphrase: str) -> bytes:
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(12)
    key = _derive_key(passphrase, salt)
    ct = AESGCM(key).encrypt(nonce, plaintext, HEADER_MAGIC)
    return HEADER_MAGIC + salt + nonce + ct


def decrypt_bytes(blob: bytes, passphrase: str) -> bytes:
    if not blob.startswith(HEADER_MAGIC):
        raise BadPassphraseError("unrecognised file magic")
    salt = blob[len(HEADER_MAGIC):len(HEADER_MAGIC) + 16]
    nonce = blob[len(HEADER_MAGIC) + 16:len(HEADER_MAGIC) + 28]
    ct = blob[len(HEADER_MAGIC) + 28:]
    key = _derive_key(passphrase, salt)
    try:
        return AESGCM(key).decrypt(nonce, ct, HEADER_MAGIC)
    except Exception as e:
        raise BadPassphraseError("passphrase or file integrity check failed") from e


@dataclass
class LearnerState:
    learner_id: str
    display_name: str = ""
    mastery: dict[str, float] = field(default_factory=dict)
    sessions: int = 0
    last_seen_ts: float = 0.0
    recent_items: list[str] = field(default_factory=list)
    last_parent_report_week: str = ""


class EncryptedLearnerStore:
    """High-level API for the encrypted SQLite file."""

    def __init__(self, path: str | Path, passphrase: str):
        self.path = Path(path)
        self.passphrase = passphrase
        self._conn: sqlite3.Connection | None = None
        self._tmp: Path | None = None

    # ---- life cycle ----
    def open(self) -> None:
        fd, tmp = tempfile.mkstemp(prefix="mtut_", suffix=".db")
        os.close(fd)
        self._tmp = Path(tmp)
        if self.path.exists():
            plaintext = decrypt_bytes(self.path.read_bytes(), self.passphrase)
            self._tmp.write_bytes(plaintext)
        self._conn = sqlite3.connect(self._tmp)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS learners (
                learner_id TEXT PRIMARY KEY,
                display_name TEXT,
                mastery TEXT,
                sessions INTEGER DEFAULT 0,
                last_seen_ts REAL DEFAULT 0,
                recent_items TEXT,
                last_parent_report_week TEXT
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                learner_id TEXT,
                ts REAL,
                item_id TEXT,
                skill TEXT,
                correct INTEGER,
                response TEXT,
                lang TEXT
            )
        """)
        self._conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.commit()
            self._conn.close()
            self._conn = None
        if self._tmp and self._tmp.exists():
            plaintext = self._tmp.read_bytes()
            enc = encrypt_bytes(plaintext, self.passphrase)
            self.path.write_bytes(enc)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
            try:
                os.unlink(self._tmp)
            except OSError:
                pass
            self._tmp = None

    @contextmanager
    def session(self) -> Iterator["EncryptedLearnerStore"]:
        self.open()
        try:
            yield self
        finally:
            self.close()

    # ---- learner ops ----
    def upsert_learner(self, state: LearnerState) -> None:
        assert self._conn is not None
        self._conn.execute(
            """INSERT INTO learners
               (learner_id, display_name, mastery, sessions, last_seen_ts, recent_items, last_parent_report_week)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(learner_id) DO UPDATE SET
                   display_name=excluded.display_name,
                   mastery=excluded.mastery,
                   sessions=excluded.sessions,
                   last_seen_ts=excluded.last_seen_ts,
                   recent_items=excluded.recent_items,
                   last_parent_report_week=excluded.last_parent_report_week
            """,
            (
                state.learner_id, state.display_name, json.dumps(state.mastery),
                state.sessions, state.last_seen_ts, json.dumps(state.recent_items),
                state.last_parent_report_week,
            ),
        )

    def get_learner(self, learner_id: str) -> LearnerState | None:
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT learner_id, display_name, mastery, sessions, last_seen_ts, recent_items, last_parent_report_week "
            "FROM learners WHERE learner_id = ?",
            (learner_id,),
        ).fetchone()
        if not row:
            return None
        return LearnerState(
            learner_id=row[0],
            display_name=row[1] or "",
            mastery=json.loads(row[2] or "{}"),
            sessions=int(row[3] or 0),
            last_seen_ts=float(row[4] or 0.0),
            recent_items=json.loads(row[5] or "[]"),
            last_parent_report_week=row[6] or "",
        )

    def list_learners(self) -> list[LearnerState]:
        assert self._conn is not None
        ids = [r[0] for r in self._conn.execute("SELECT learner_id FROM learners").fetchall()]
        return [self.get_learner(i) for i in ids if self.get_learner(i)]

    def log_event(self, learner_id: str, item_id: str, skill: str,
                  correct: bool, response: str, lang: str) -> None:
        assert self._conn is not None
        self._conn.execute(
            "INSERT INTO events (learner_id, ts, item_id, skill, correct, response, lang) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (learner_id, time.time(), item_id, skill, int(correct), response, lang),
        )

    def events_for_week(self, learner_id: str, since_ts: float) -> list[dict[str, Any]]:
        assert self._conn is not None
        rows = self._conn.execute(
            "SELECT ts, item_id, skill, correct FROM events "
            "WHERE learner_id = ? AND ts >= ? ORDER BY ts",
            (learner_id, since_ts),
        ).fetchall()
        return [
            {"ts": r[0], "item_id": r[1], "skill": r[2], "correct": bool(r[3])}
            for r in rows
        ]


__all__ = [
    "EncryptedLearnerStore", "LearnerState",
    "BadPassphraseError", "encrypt_bytes", "decrypt_bytes",
]
