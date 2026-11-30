"""Small deterministic I/O and seed helpers for occlusion generation."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image


def derive_seed(global_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{global_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF


def save_png_no_clobber(path: Path, array: np.ndarray, *, compress_level: int = 3) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".incomplete")
    Image.fromarray(array).save(temporary, format="PNG", compress_level=compress_level, optimize=False)
    os.replace(temporary, path)
