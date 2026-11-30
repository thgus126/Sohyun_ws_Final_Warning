"""Deterministic synthetic rain/snow layers for paired-sensor research."""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np


_SURFACE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, ...]] = {}


def _freeze_config(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple((str(key), _freeze_config(item)) for key, item in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_config(item) for item in value)
    return value


def _cached_surface(key: tuple[Any, ...]) -> tuple[np.ndarray, ...] | None:
    return _SURFACE_CACHE.get(key)


def _store_surface(key: tuple[Any, ...], value: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    if len(_SURFACE_CACHE) >= 4:
        _SURFACE_CACHE.pop(next(iter(_SURFACE_CACHE)))
    _SURFACE_CACHE[key] = value
    return value


def _validate(clean_rgb: np.ndarray, config: Mapping[str, Any]) -> tuple[int, int]:
    image = np.asarray(clean_rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("clean_rgb must be uint8 HWC RGB")
    if not config:
        raise ValueError("weather config is empty")
    return image.shape[1], image.shape[0]


def _haze(clean: np.ndarray, colour: np.ndarray, alpha: float, sigma: float) -> np.ndarray:
    if not 0.0 <= alpha < 1.0 or sigma < 0.0:
        raise ValueError("invalid haze parameters")
    source = clean.astype(np.float32)
    blurred = cv2.GaussianBlur(clean, (0, 0), sigma).astype(np.float32) if sigma else source
    low_contrast = (blurred - 127.5) * (1.0 - 0.45 * alpha) + 127.5
    return np.clip(low_contrast * (1.0 - alpha) + colour * alpha, 0.0, 255.0)


def _smooth_random_field(
    rng: np.random.Generator,
    width: int,
    height: int,
    grid_hw: tuple[int, int],
    sigma_px: float,
) -> np.ndarray:
    grid_h, grid_w = map(int, grid_hw)
    if grid_h < 2 or grid_w < 2:
        raise ValueError("surface grid must be at least 2x2")
    field = rng.normal(0.0, 1.0, (grid_h, grid_w)).astype(np.float32)
    field = cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)
    if sigma_px > 0:
        field = cv2.GaussianBlur(field, (0, 0), sigma_px)
    field -= float(field.mean())
    field /= max(float(field.std()), 1e-6)
    return field


def _surface_mask(
    width: int,
    height: int,
    *,
    rng: np.random.Generator,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Build one sequence-fixed protection-window contamination field."""
    coverage = float(config["coverage"])
    if not 0.0 < coverage < 1.0:
        raise ValueError("surface coverage must be between zero and one")
    field = _smooth_random_field(
        rng, width, height, tuple(config["grid_hw"]), float(config["field_sigma_px"])
    )
    blob_count = int(config["blob_count"])
    blob_layer = np.zeros((height, width), np.float32)
    min_fraction, max_fraction = map(float, config["blob_radius_fraction_range"])
    for _ in range(blob_count):
        radius = rng.uniform(min_fraction, max_fraction) * min(width, height)
        centre = (round(rng.uniform(0, width)), round(rng.uniform(0, height)))
        axes = (max(1, round(radius * rng.uniform(0.65, 1.35))), max(1, round(radius)))
        cv2.ellipse(blob_layer, centre, axes, rng.uniform(-35, 35), 0, 360,
                    float(rng.uniform(0.65, 1.25)), -1, cv2.LINE_AA)
    if float(config.get("edge_bias", 0.0)) > 0:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = np.abs((xx + 0.5) / width - 0.5) * 2.0
        ny = np.abs((yy + 0.5) / height - 0.5) * 2.0
        field += float(config["edge_bias"]) * np.maximum(nx, ny)
    field += float(config["blob_weight"]) * cv2.GaussianBlur(
        blob_layer, (0, 0), float(config["blob_sigma_px"])
    )
    threshold = float(np.quantile(field, 1.0 - coverage))
    softness = float(config["softness"])
    if softness <= 0:
        raise ValueError("surface softness must be positive")
    return np.clip((field - threshold) / softness + 0.5, 0.0, 1.0).astype(np.float32)


def _apply_rain_surface(
    value: np.ndarray, *, width: int, height: int, sequence_seed: int,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    key = ("rain", int(sequence_seed), width, height, _freeze_config(config))
    cached = _cached_surface(key)
    if cached is None:
        rng = np.random.default_rng(int(sequence_seed) ^ 0x5A17C0DE)
        mask = _surface_mask(width, height, rng=rng, config=config)
        displacement = float(config["distortion_px"])
        dx = _smooth_random_field(rng, width, height, tuple(config["distortion_grid_hw"]),
                                  float(config["distortion_sigma_px"])) * displacement
        dy = _smooth_random_field(rng, width, height, tuple(config["distortion_grid_hw"]),
                                  float(config["distortion_sigma_px"])) * displacement
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        mask, map_x, map_y = _store_surface(key, (mask, xx + dx, yy + dy))
    else:
        mask, map_x, map_y = cached
    distorted = cv2.remap(value.astype(np.float32), map_x, map_y,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    blurred = cv2.GaussianBlur(distorted, (0, 0), float(config["blur_sigma_px"]))
    contrast = float(config["contrast"])
    target = (blurred - 127.5) * contrast + 127.5
    tint = float(config["tint_fraction"])
    target = target * (1.0 - tint) + np.asarray(config["tint_rgb"], np.float32) * tint
    alpha = np.clip(mask * float(config["opacity"]), 0.0, 1.0)
    result = value * (1.0 - alpha[..., None]) + target * alpha[..., None]
    kernel = np.ones((5, 5), np.uint8)
    rim = np.clip(cv2.dilate(mask, kernel) - cv2.erode(mask, kernel), 0.0, 1.0)
    rim *= float(config["rim_highlight_opacity"])
    result = result * (1.0 - rim[..., None]) + 238.0 * rim[..., None]
    effective = 1.0 - (1.0 - alpha) * (1.0 - rim)
    return np.clip(result, 0.0, 255.0), np.clip(effective, 0.0, 1.0)


def _apply_snow_surface(
    value: np.ndarray, *, width: int, height: int, sequence_seed: int,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    key = ("snow", int(sequence_seed), width, height, _freeze_config(config))
    cached = _cached_surface(key)
    if cached is None:
        rng = np.random.default_rng(int(sequence_seed) ^ 0x7E11A9D3)
        mask = _surface_mask(width, height, rng=rng, config=config)
        texture = _smooth_random_field(rng, width, height, tuple(config["texture_grid_hw"]),
                                       float(config["texture_sigma_px"]))
        mask, texture = _store_surface(key, (mask, texture))
    else:
        mask, texture = cached
    blurred = cv2.GaussianBlur(value.astype(np.float32), (0, 0), float(config["blur_sigma_px"]))
    snow_colour = np.asarray(config["snow_rgb"], np.float32)
    snow_texture = np.clip(snow_colour + texture[..., None] * float(config["texture_amplitude"]), 0, 255)
    scene_fraction = float(config["scene_fraction"])
    target = blurred * scene_fraction + snow_texture * (1.0 - scene_fraction)
    alpha = np.clip(mask * float(config["opacity"]), 0.0, 1.0)
    result = value * (1.0 - alpha[..., None]) + target * alpha[..., None]
    return np.clip(result, 0.0, 255.0), alpha


def apply_rain(clean_rgb: np.ndarray, *, sequence_seed: int, frame_index: int,
               config: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Add coherent rain streaks, fixed window droplets, and atmospheric veil."""
    width, height = _validate(clean_rgb, config)
    clean = np.asarray(clean_rgb)
    before = clean.copy()
    rng = np.random.default_rng(int(sequence_seed))
    count = int(config["streak_count"])
    droplets = int(config["window_droplet_count"])
    x0 = rng.uniform(-0.1 * width, 1.1 * width, count)
    y0 = rng.uniform(0.0, height, count)
    speed = rng.uniform(*map(float, config["fall_speed_px_per_frame_range"]), count)
    length = rng.uniform(*map(float, config["streak_length_px_range"]), count)
    thick = rng.integers(1, int(config["maximum_streak_thickness_px"]) + 1, count)
    slant = float(config["slant_px_per_length"])
    y = np.mod(y0 + speed * float(frame_index), height + length) - length
    x = np.mod(x0 + slant * speed * float(frame_index), 1.2 * width) - 0.1 * width
    streak_alpha = np.zeros((height, width), np.float32)
    for px, py, size, line_width in zip(x, y, length, thick, strict=True):
        cv2.line(streak_alpha, (round(px), round(py)),
                 (round(px + slant * size), round(py + size)), 1.0,
                 int(line_width), cv2.LINE_AA)
    streak_alpha = cv2.GaussianBlur(streak_alpha, (0, 0), float(config["streak_blur_sigma_px"]))
    streak_alpha = np.clip(streak_alpha * float(config["streak_opacity"]), 0.0, 1.0)

    droplet_alpha = np.zeros((height, width), np.float32)
    for px, py, radius in zip(rng.uniform(0, width, droplets), rng.uniform(0, height, droplets),
                              rng.uniform(*map(float, config["droplet_radius_px_range"]), droplets), strict=True):
        cv2.ellipse(droplet_alpha, (round(px), round(py)),
                    (max(1, round(radius * 0.65)), max(1, round(radius))),
                    0, 0, 360, 1.0, -1, cv2.LINE_AA)
    droplet_alpha = cv2.GaussianBlur(droplet_alpha, (0, 0), float(config["droplet_edge_sigma_px"]))
    droplet_alpha = np.clip(droplet_alpha * float(config["droplet_opacity"]), 0.0, 1.0)
    haze_alpha = float(config["haze_alpha"])
    value = _haze(clean, np.asarray(config["haze_colour_rgb"], np.float32), haze_alpha,
                  float(config["background_blur_sigma_px"]))
    blurred = cv2.GaussianBlur(clean, (0, 0), float(config["droplet_blur_sigma_px"])).astype(np.float32)
    value = value * (1 - droplet_alpha[..., None]) + blurred * droplet_alpha[..., None]
    value = value * (1 - streak_alpha[..., None]) + np.asarray(config["streak_colour_rgb"], np.float32) * streak_alpha[..., None]
    alpha = 1 - (1 - haze_alpha) * (1 - droplet_alpha) * (1 - streak_alpha)
    surface_alpha = np.zeros((height, width), np.float32)
    surface_config = config.get("surface_contamination", {})
    if surface_config.get("enabled", False):
        value, surface_alpha = _apply_rain_surface(
            value, width=width, height=height, sequence_seed=sequence_seed,
            config=surface_config,
        )
        alpha = 1.0 - (1.0 - alpha) * (1.0 - surface_alpha)
    output = np.clip(np.rint(value), 0, 255).astype(np.uint8)
    if not np.array_equal(clean, before):
        raise RuntimeError("rain effect mutated clean image")
    return output, np.clip(alpha, 0, 1), {
        "sequence_seed": int(sequence_seed), "frame_index": int(frame_index),
        "temporal_policy": "ABSOLUTE_FRAME_INDEX_COHERENT_PARTICLE_MOTION",
        "surface_binary_coverage": float((surface_alpha > 0.5).mean()),
        "surface_alpha_mean": float(surface_alpha.mean()),
    }


def apply_snow(clean_rgb: np.ndarray, *, sequence_seed: int, frame_index: int,
               config: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Add depth-varying, temporally coherent snow and atmospheric veil."""
    width, height = _validate(clean_rgb, config)
    clean = np.asarray(clean_rgb)
    before = clean.copy()
    rng = np.random.default_rng(int(sequence_seed))
    count = int(config["flake_count"])
    x0, y0, depth = rng.uniform(0, width, count), rng.uniform(0, height, count), rng.uniform(0, 1, count)
    speed = rng.uniform(*map(float, config["fall_speed_px_per_frame_range"]), count)
    radii = np.interp(depth, (0, 1), tuple(map(float, config["flake_radius_px_range"])))
    phase = rng.uniform(0, 2 * np.pi, count)
    frame = float(frame_index)
    y = np.mod(y0 + speed * frame, height + 2 * radii) - radii
    x = np.mod(x0 + float(config["horizontal_drift_px"]) *
               np.sin(frame * float(config["drift_frequency"]) + phase), width)
    far, near = np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
    for px, py, radius, z in zip(x, y, radii, depth, strict=True):
        cv2.circle(near if z > 0.58 else far, (round(px), round(py)), max(1, round(radius)),
                   float(0.45 + 0.55 * z), -1, cv2.LINE_AA)
    far = cv2.GaussianBlur(far, (0, 0), float(config["far_flake_blur_sigma_px"]))
    near = cv2.GaussianBlur(near, (0, 0), float(config["near_flake_blur_sigma_px"]))
    flakes = np.clip((far + near) * float(config["flake_opacity"]), 0, 1)
    haze_alpha = float(config["haze_alpha"])
    value = _haze(clean, np.asarray(config["haze_colour_rgb"], np.float32), haze_alpha,
                  float(config["background_blur_sigma_px"]))
    value = value * (1 - flakes[..., None]) + np.asarray(config["flake_colour_rgb"], np.float32) * flakes[..., None]
    alpha = 1 - (1 - haze_alpha) * (1 - flakes)
    surface_alpha = np.zeros((height, width), np.float32)
    surface_config = config.get("surface_contamination", {})
    if surface_config.get("enabled", False):
        value, surface_alpha = _apply_snow_surface(
            value, width=width, height=height, sequence_seed=sequence_seed,
            config=surface_config,
        )
        alpha = 1.0 - (1.0 - alpha) * (1.0 - surface_alpha)
    output = np.clip(np.rint(value), 0, 255).astype(np.uint8)
    if not np.array_equal(clean, before):
        raise RuntimeError("snow effect mutated clean image")
    return output, np.clip(alpha, 0, 1), {
        "sequence_seed": int(sequence_seed), "frame_index": int(frame_index),
        "temporal_policy": "ABSOLUTE_FRAME_INDEX_COHERENT_PARTICLE_MOTION",
        "surface_binary_coverage": float((surface_alpha > 0.5).mean()),
        "surface_alpha_mean": float(surface_alpha.mean()),
    }


def apply_weather(clean_rgb: np.ndarray, condition: str, *, sequence_seed: int,
                  frame_index: int, config: Mapping[str, Any]):
    if condition == "rain_heavy":
        return apply_rain(clean_rgb, sequence_seed=sequence_seed, frame_index=frame_index, config=config)
    if condition == "snow_heavy":
        return apply_snow(clean_rgb, sequence_seed=sequence_seed, frame_index=frame_index, config=config)
    raise ValueError(f"unsupported weather condition: {condition}")
