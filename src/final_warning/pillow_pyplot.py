"""Tiny pyplot-compatible renderer used when matplotlib is unavailable.

It intentionally implements only the calls made by evidence_value.v1 tools.
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

from PIL import Image, ImageDraw


class _Axes:
    def __init__(self) -> None:
        self.points: list[tuple[float, float, str]] = []
        self.lines: list[tuple[list[float], list[float], str]] = []
        self.labels: list[tuple[str, float, float]] = []
        self.title = ""
        self.xlabel = ""
        self.ylabel = ""
        self.xlog = False
        self.ylim: tuple[float, float] | None = None

    def scatter(self, xs, ys, marker="o", **kwargs):
        self.points.extend((float(x), float(y), str(marker)) for x, y in zip(xs, ys))

    def plot(self, xs, ys, **kwargs):
        self.lines.append(([float(x) for x in xs], [float(y) for y in ys], str(kwargs.get("linestyle", "-"))))

    def annotate(self, label, xy, **kwargs): self.labels.append((str(label), float(xy[0]), float(xy[1])))
    def set_xscale(self, value): self.xlog = value == "log"
    def set_xlabel(self, value): self.xlabel = str(value)
    def set_ylabel(self, value): self.ylabel = str(value)
    def set_title(self, value): self.title = str(value)
    def set_ylim(self, a, b): self.ylim = (float(a), float(b))
    def set_yticks(self, value): pass
    def grid(self, *args, **kwargs): pass


class _Figure:
    def __init__(self, axes: _Axes, figsize=(10, 6)) -> None:
        self.axes = axes
        self.width = max(800, int(float(figsize[0]) * 150))
        self.height = max(500, int(float(figsize[1]) * 120))

    def tight_layout(self): pass

    def savefig(self, path, dpi=150):
        image = Image.new("RGB", (self.width, self.height), "white")
        draw = ImageDraw.Draw(image)
        left, top, right, bottom = 110, 100, self.width - 60, self.height - 100
        draw.rectangle((left, top, right, bottom), outline=(70, 70, 70), width=2)
        values_x = [x for x, _, _ in self.axes.points] + [x for xs, _, _ in self.axes.lines for x in xs]
        values_y = [y for _, y, _ in self.axes.points] + [y for _, ys, _ in self.axes.lines for y in ys]
        if not values_x: values_x = [1.0, 10.0]
        if not values_y: values_y = [0.0, 1.0]
        tx = (lambda x: math.log10(max(x, 1e-12))) if self.axes.xlog else (lambda x: x)
        xmin, xmax = min(map(tx, values_x)), max(map(tx, values_x))
        if xmin == xmax: xmin -= .5; xmax += .5
        if self.axes.ylim is not None: ymin, ymax = self.axes.ylim
        else:
            ymin, ymax = min(values_y), max(values_y)
            if ymin == ymax: ymin -= .5; ymax += .5
        def project(x, y):
            px = left + (tx(x) - xmin) / (xmax - xmin) * (right - left)
            py = bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
            return int(px), int(py)
        for xs, ys, style in self.axes.lines:
            coords = [project(x, y) for x, y in zip(xs, ys)]
            if len(coords) >= 2: draw.line(coords, fill=(120, 120, 120), width=2)
        for x, y, marker in self.axes.points:
            px, py = project(x, y)
            if marker == "x":
                draw.line((px-7, py-7, px+7, py+7), fill=(210, 60, 50), width=3)
                draw.line((px-7, py+7, px+7, py-7), fill=(210, 60, 50), width=3)
            else: draw.ellipse((px-7, py-7, px+7, py+7), fill=(35, 99, 210), outline="black")
        for label, x, y in self.axes.labels:
            px, py = project(x, y); draw.text((px+7, py-18), label, fill="black")
        draw.text((left, 28), self.axes.title, fill="black")
        draw.text((left, self.height-45), self.axes.xlabel, fill="black")
        if self.axes.ylabel: draw.text((12, top), self.axes.ylabel, fill="black")
        image.save(Path(path), format="PNG", optimize=True)


def install() -> None:
    pyplot = types.ModuleType("matplotlib.pyplot")
    def subplots(figsize=(10, 6)):
        axes = _Axes(); return _Figure(axes, figsize), axes
    pyplot.subplots = subplots
    pyplot.close = lambda *args, **kwargs: None
    package = types.ModuleType("matplotlib")
    package.pyplot = pyplot
    sys.modules.setdefault("matplotlib", package)
    sys.modules.setdefault("matplotlib.pyplot", pyplot)
