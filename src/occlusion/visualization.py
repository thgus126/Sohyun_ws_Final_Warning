"""Human-readable review panels for the camera-occlusion dataset."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _thumbnail(array: np.ndarray, size_wh: tuple[int, int]) -> Image.Image:
    return Image.fromarray(array, mode="RGB").resize(size_wh, Image.Resampling.LANCZOS)


def _mask_overlay(clean: np.ndarray, mask: np.ndarray, size_wh: tuple[int, int]) -> Image.Image:
    base = clean.astype(np.float32)
    tint = np.zeros_like(base)
    tint[..., 0] = 255.0
    alpha = np.clip(mask[..., None].astype(np.float32) * 0.55, 0.0, 0.55)
    overlay = np.clip(base * (1.0 - alpha) + tint * alpha, 0.0, 255.0).astype(np.uint8)
    return _thumbnail(overlay, size_wh)


def build_condition_panel(
    clean: np.ndarray,
    outputs: Mapping[str, np.ndarray],
    masks: Mapping[str, np.ndarray],
    *,
    sequence: str,
    sync_frame: str,
) -> bytes:
    """Return a two-row PNG: clean + six effects, followed by mask overlays."""

    names = list(outputs)
    if not names or set(names) != set(masks):
        raise ValueError("preview requires matching non-empty output and mask entries")
    thumb_size = (274, 219)
    header_height = 44
    row_label_height = 26
    width = thumb_size[0] * (len(names) + 1)
    height = header_height + (row_label_height + thumb_size[1]) * 2
    canvas = Image.new("RGB", (width, height), (12, 21, 34))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((12, 14), f"{sequence}/{sync_frame} | fixed rail-corridor-targeted window occlusion", fill="white", font=font)
    labels = ["clean"] + names
    images = [_thumbnail(clean, thumb_size)] + [_thumbnail(outputs[name], thumb_size) for name in names]
    y = header_height + row_label_height
    for index, (label, image) in enumerate(zip(labels, images)):
        x = index * thumb_size[0]
        draw.text((x + 6, header_height + 7), label, fill=(218, 232, 248), font=font)
        canvas.paste(image, (x, y))
    second_header = y + thumb_size[1]
    draw.text((6, second_header + 7), "clean reference", fill=(218, 232, 248), font=font)
    canvas.paste(_thumbnail(clean, thumb_size), (0, second_header + row_label_height))
    for index, name in enumerate(names, start=1):
        x = index * thumb_size[0]
        draw.text((x + 6, second_header + 7), f"{name} mask", fill=(218, 232, 248), font=font)
        canvas.paste(_mask_overlay(clean, masks[name], thumb_size), (x, second_header + row_label_height))
    buffer = BytesIO()
    canvas.save(buffer, format="PNG", compress_level=4, optimize=False)
    return buffer.getvalue()


def build_rail_target_panel(
    clean: np.ndarray,
    rail_corridor: np.ndarray,
    rail_prior: np.ndarray,
    fitted_lines: np.ndarray,
) -> bytes:
    """Render the fixed rail interior and dilated placement prior for review only."""

    image = clean.copy()
    corridor_edge = cv2.Canny((rail_corridor * 255).astype(np.uint8), 64, 128) > 0
    prior_edge = cv2.Canny((rail_prior * 255).astype(np.uint8), 64, 128) > 0
    image[prior_edge] = np.asarray([40, 185, 255], dtype=np.uint8)
    image[corridor_edge] = np.asarray([90, 255, 130], dtype=np.uint8)
    for index, line in enumerate(fitted_lines):
        colour = (255, 215, 35) if index == 0 else (70, 255, 130)
        cv2.line(
            image,
            tuple(np.rint(line[0]).astype(int)),
            tuple(np.rint(line[1]).astype(int)),
            colour,
            thickness=5,
            lineType=cv2.LINE_AA,
        )
    buffer = BytesIO()
    Image.fromarray(image, mode="RGB").save(buffer, format="PNG", compress_level=4, optimize=False)
    return buffer.getvalue()


def open_video_writer(
    path: Path,
    *,
    codec: str,
    fps: float,
    size_wh: tuple[int, int],
) -> cv2.VideoWriter:
    """Open a fail-checked preview-only video writer."""

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size_wh)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"cannot open video writer: {path}")
    return writer


def write_video_frame(writer: cv2.VideoWriter, rgb: np.ndarray, size_wh: tuple[int, int]) -> None:
    resized = cv2.resize(rgb, size_wh, interpolation=cv2.INTER_AREA)
    writer.write(cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
