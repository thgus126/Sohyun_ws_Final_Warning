"""Frozen SAM3 and SigLIP teacher wrappers with mutation audits."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable
from contextlib import nullcontext

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SamDetection:
    source_prompt: str
    category_hint: str
    score: float
    box_xyxy: tuple[float, float, float, float]
    mask: np.ndarray


def parameter_digest(module: torch.nn.Module) -> str:
    """Fast mutation sentinel based on tensor identity metadata and versions.

    Checkpoint bytes are independently SHA-256 bound by the asset audit.  The
    internal tensor version counter changes on in-place optimizer/update writes,
    so this sentinel avoids copying multi-gigabyte teachers back to CPU.
    """
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters(), key=lambda item: item[0]):
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(parameter.shape)).encode("utf-8"))
        digest.update(str(parameter.dtype).encode("utf-8"))
        digest.update(str(parameter.device).encode("utf-8"))
        digest.update(str(parameter._version).encode("utf-8"))
    return digest.hexdigest()


def freeze_teacher(module: torch.nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None


def assert_frozen(module: torch.nn.Module) -> dict[str, int | bool]:
    parameters = tuple(module.parameters())
    trainable = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    gradients = sum(1 for parameter in parameters if parameter.grad is not None)
    if module.training or trainable or gradients:
        raise RuntimeError(f"teacher freeze violation: training={module.training}, trainable={trainable}, gradients={gradients}")
    return {"eval_mode": True, "trainable_parameters": 0, "gradient_tensors": 0, "parameter_count": sum(p.numel() for p in parameters)}


class FrozenSam3:
    def __init__(self, checkpoint: str | Path, device: str, confidence_threshold: float = 0.35) -> None:
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self.device = device
        # This SAM3 builder moves weights only for the literal string "cuda";
        # Sam3Processor itself accepts the explicit logical device "cuda:0".
        builder_device = "cuda" if device.startswith("cuda") else device
        self.model = build_sam3_image_model(
            device=builder_device,
            checkpoint_path=str(Path(checkpoint).resolve(strict=True)),
            load_from_HF=False,
            eval_mode=True,
            compile=False,
        )
        freeze_teacher(self.model)
        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=confidence_threshold)
        self.initial_digest = parameter_digest(self.model)

    @torch.inference_mode()
    def predict(self, image: Image.Image, prompts: dict[str, Iterable[str]]) -> list[SamDetection]:
        autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.device.startswith("cuda") else nullcontext()
        detections: list[SamDetection] = []
        with autocast:
            state = self.processor.set_image(image)
            for category, aliases in prompts.items():
                for prompt in aliases:
                    self.processor.reset_all_prompts(state)
                    output = self.processor.set_text_prompt(prompt=str(prompt), state=state)
                    masks = output["masks"].detach().cpu().numpy()
                    boxes = output["boxes"].detach().float().cpu().numpy()
                    scores = output["scores"].detach().float().cpu().numpy()
                    for mask, box, score in zip(masks, boxes, scores, strict=True):
                        binary = np.asarray(mask).squeeze().astype(np.bool_)
                        if not binary.any():
                            continue
                        detections.append(SamDetection(
                            source_prompt=str(prompt), category_hint=category, score=float(score),
                            box_xyxy=tuple(float(v) for v in box), mask=binary,
                        ))
        return deduplicate_detections(detections)

    def audit(self) -> dict[str, object]:
        state = assert_frozen(self.model)
        state["parameter_digest_unchanged"] = parameter_digest(self.model) == self.initial_digest
        if not state["parameter_digest_unchanged"]:
            raise RuntimeError("SAM3 parameter bytes changed")
        return state


class FrozenSiglip:
    PROTOTYPES = {
        "PERSON": ["a photo of a person", "a pedestrian on railway tracks"],
        "CAR": ["a photo of a car", "a road vehicle", "a truck or work vehicle"],
        "UNKNOWN_OBSTACLE": ["an unknown obstacle", "debris or a fallen object", "construction material or vegetation on railway tracks"],
    }

    def __init__(self, model_path: str | Path, device: str) -> None:
        from transformers import AutoModel, AutoProcessor
        path = str(Path(model_path).resolve(strict=True))
        self.device = device
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(device)
        freeze_teacher(self.model)
        self.initial_digest = parameter_digest(self.model)
        self.prototype_names = tuple(self.PROTOTYPES)
        texts = [text for category in self.prototype_names for text in self.PROTOTYPES[category]]
        inputs = self.processor(text=texts, padding="max_length", return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            embeddings = self.model.get_text_features(**inputs)
        self.text_embeddings = F.normalize(embeddings, dim=-1)
        counts = [len(self.PROTOTYPES[name]) for name in self.prototype_names]
        self.prototype_slices: list[slice] = []
        start = 0
        for count in counts:
            self.prototype_slices.append(slice(start, start + count))
            start += count

    @torch.inference_mode()
    def encode_crops(self, crops: list[Image.Image]) -> tuple[np.ndarray, list[dict[str, float]]]:
        if not crops:
            return np.empty((0, 768), dtype=np.float32), []
        inputs = self.processor(images=crops, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        embeddings = F.normalize(self.model.get_image_features(pixel_values=pixel_values), dim=-1)
        similarities = embeddings @ self.text_embeddings.T
        category_scores = torch.stack([torch.logsumexp(similarities[:, section], dim=1) for section in self.prototype_slices], dim=1)
        probabilities = torch.softmax(category_scores, dim=1).cpu().numpy()
        score_rows = [dict(zip(self.prototype_names, map(float, row), strict=True)) for row in probabilities]
        return embeddings.cpu().numpy().astype(np.float32), score_rows

    def audit(self) -> dict[str, object]:
        state = assert_frozen(self.model)
        state["parameter_digest_unchanged"] = parameter_digest(self.model) == self.initial_digest
        if not state["parameter_digest_unchanged"]:
            raise RuntimeError("SigLIP parameter bytes changed")
        return state


def deduplicate_detections(detections: list[SamDetection], iou_threshold: float = 0.75) -> list[SamDetection]:
    selected: list[SamDetection] = []
    for candidate in sorted(detections, key=lambda item: (-item.score, item.category_hint, item.source_prompt, item.box_xyxy)):
        duplicate = False
        for existing in selected:
            intersection = np.logical_and(candidate.mask, existing.mask).sum()
            union = np.logical_or(candidate.mask, existing.mask).sum()
            if union and intersection / union >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            selected.append(candidate)
    return selected


def masked_crop(image: Image.Image, mask: np.ndarray, box_xyxy: tuple[float, float, float, float], padding: int = 12) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    x0, y0, x1, y1 = box_xyxy
    left = max(0, int(np.floor(x0)) - padding)
    top = max(0, int(np.floor(y0)) - padding)
    right = min(rgb.shape[1], int(np.ceil(x1)) + padding)
    bottom = min(rgb.shape[0], int(np.ceil(y1)) + padding)
    if right <= left or bottom <= top:
        raise ValueError("empty SAM3 crop")
    crop = rgb[top:bottom, left:right].copy()
    local_mask = mask[top:bottom, left:right]
    crop[~local_mask] = 127
    return Image.fromarray(crop, mode="RGB")


def encode_binary_mask_rle(mask: np.ndarray) -> dict[str, object]:
    flat = np.asarray(mask, dtype=np.bool_).reshape(-1, order="F")
    transitions = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate([np.asarray([0]), transitions, np.asarray([flat.size])])
    runs = np.diff(boundaries).astype(np.int64).tolist()
    counts = ([0] + runs) if flat.size and bool(flat[0]) else runs
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts, "order": "F", "encoding": "uncompressed_rle"}


def decode_binary_mask_rle(value: dict[str, object]) -> np.ndarray:
    if value.get("encoding") != "uncompressed_rle" or value.get("order") != "F":
        raise ValueError("unsupported mask encoding")
    size = value.get("size")
    counts = value.get("counts")
    if not isinstance(size, list) or len(size) != 2 or not isinstance(counts, list):
        raise ValueError("invalid mask RLE payload")
    total = int(size[0]) * int(size[1])
    flat = np.empty(total, dtype=np.bool_)
    cursor = 0
    foreground = False
    for count_value in counts:
        count = int(count_value)
        if count < 0 or cursor + count > total:
            raise ValueError("invalid mask RLE run")
        flat[cursor:cursor + count] = foreground
        cursor += count
        foreground = not foreground
    if cursor != total:
        raise ValueError("mask RLE does not cover the declared shape")
    return flat.reshape((int(size[0]), int(size[1])), order="F")
