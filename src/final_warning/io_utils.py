"""Deterministic IO and no-clobber publication helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def exclusive_write_bytes(path: str | Path, payload: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        raise


def exclusive_write_json(path: str | Path, value: Any) -> None:
    exclusive_write_bytes(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n")


def exclusive_write_jsonl(path: str | Path, rows: Iterable[Any]) -> tuple[int, str]:
    payload = b"".join(canonical_json_bytes(row) for row in rows)
    exclusive_write_bytes(path, payload)
    return payload.count(b"\n"), sha256_bytes(payload)


def require_within(path: str | Path, root: str | Path) -> Path:
    resolved = Path(path).resolve(strict=False)
    base = Path(root).resolve(strict=True)
    if resolved != base and base not in resolved.parents:
        raise ValueError(f"path escapes required root: {resolved} not under {base}")
    return resolved

