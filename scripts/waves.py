# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy==2.6.0", "pillow==13.0.0"]
#
# [tool.ty.project-manager]
# script = "uv"
# ///
"""Draws the README hero: rolling waves, dithered in five shades of blue.

The bottom dissolves into transparency, so it blends into any GitHub theme.

    uv run scripts/waves.py

Writes assets/waves.webp, and assets/waves-still.png for reduced motion.
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SHADES = ["#0b1d45", "#143f94", "#2a78f0", "#8cc4ff", "#f5faff"]
W, H = 294, 124  # dither pixels
FADE = 26  # rows at the bottom that dissolve into the page
SCALE = 6  # screen pixels per dither pixel, sharp on 2x displays
FRAMES, MS = 48, 110
SS = 4  # super-sampling while drawing

# Back to front: base line, height, waves across, waves traveled per loop, lean, tone
LAYERS = [
    (58, 12, 5, 1, 4, 0.60),
    (70, 18, 4, 1, 8, 0.47),
    (86, 26, 3, 1, 14, 0.34),
    (104, 27, 2, 1, 17, 0.19),
    (121, 20, 3, 1, 9, 0.06),
]


def bayer(n):
    m = np.array([[0]])
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / n / n


THRESHOLD = np.tile(bayer(8), (H // 8 + 1, W // 8 + 1))[:H, :W]


def dither(tone):
    levels = np.clip(tone, 0, 1) * (len(SHADES) - 1)
    return np.minimum(
        np.floor(levels) + (levels % 1 > THRESHOLD), len(SHADES) - 1
    ).astype(np.uint8)


def crest(layer, t, sink=0.0, flat=1.0):
    """The wave's outline. Points lean forward with height, so crests curl over."""
    base, height, count, speed, lean, _ = layer
    x = np.linspace(-60, W + 60, 900)
    phase = (x / W * count - speed * t + base * 0.137) % 1
    rise = np.where(
        phase < 0.68, (phase / 0.68) ** 2.3, (1 - (phase - 0.68) / 0.32) ** 1.7
    )
    swell = 1 + 0.12 * math.sin(2 * math.pi * t + base)
    y = base - height * swell * flat * rise + sink
    y += 1.1 * np.sin(x / W * 4 * math.pi + 2 * math.pi * t + base)
    return x + lean * flat * rise**3, y, rise


def draw_nested_outlines(draw, layer, t, n, grey):
    tone = layer[5]
    for k in range(9):
        x, y, _ = crest(layer, t, sink=k * (1.6 + n * 0.55), flat=1 - k * 0.075)
        glow = 0.26 * math.exp(-k / 2.2) + (0.075 if k % 2 else -0.035) * (
            1 - k / 9
        )
        outline = [(a * SS, b * SS) for a, b in zip(x, y)]
        draw.polygon(
            outline + [((W + 80) * SS, (H + 60) * SS), (-80 * SS, (H + 60) * SS)],
            fill=grey(tone + glow),
        )


def draw_foam(draw, layer, t, n):
    base, height, count, _, _, _ = layer
    x, y, rise = crest(layer, t)
    size = 0.55 + n * 0.12
    for i in range(0, len(x), 2):
        r = size * (0.55 + 1.9 * rise[i] ** 5)
        draw.ellipse(
            [(x[i] - r) * SS, (y[i] - r * 0.7) * SS,
             (x[i] + r) * SS, (y[i] + r * 1.1) * SS],
            fill=255,
        )

    rng = np.random.default_rng(n)
    for c in range(-1, count + 2):
        tip = (c + 0.68 - base * 0.137 % 1 + layer[3] * t) / count * W
        for _ in range(9 + 4 * n):
            along, drop, r = (
                rng.uniform(-0.17, 0.10) * W / count,
                rng.uniform(0, 1) ** 1.6,
                rng.uniform(0.3, 1.0),
            )
            j = int(np.clip(np.searchsorted(np.linspace(-60, W + 60, 900), tip + along), 0, 899))
            if rise[j] < 0.35:
                continue
            px, py = x[j] - 1.5 * drop, y[j] + drop * height * 0.42 * rise[j]
            r *= (0.6 + 0.28 * n) * (1 - 0.6 * drop)
            draw.ellipse(
                [(px - r) * SS, (py - r) * SS, (px + r) * SS, (py + r) * SS],
                fill=255,
            )
        if n in (2, 3):
            j = int(np.clip(np.searchsorted(np.linspace(-60, W + 60, 900), tip), 0, 899))
            for _ in range(7):
                age = (rng.random() + 2 * t) % 1
                px = x[j] + rng.uniform(-3, 9) + 9 * age
                py = y[j] - rng.uniform(5, 13) * 4 * age * (1 - age) * 0.8 + 4 * age
                r = 0.75 * (1 - age * 0.5)
                draw.ellipse(
                    [(px - r) * SS, (py - r) * SS, (px + r) * SS, (py + r) * SS],
                    fill=255,
                )


def frame(t):
    yy, xx = np.mgrid[0 : H * SS, 0 : W * SS] / SS
    sky = 0.80 - 0.34 * np.clip(1 - yy / 62, 0, 1) ** 1.2
    sky += 0.025 * np.sin(yy / 3.2 + np.sin(xx / W * 2 * math.pi + 2 * math.pi * t))
    sun = np.hypot(xx - W * 0.70, yy - 38)
    sky = np.where(sun < 21, 1.0, sky + 0.16 * np.exp(-np.clip(sun - 21, 0, None) / 13))
    image = Image.fromarray((np.clip(sky, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    grey = lambda v: int(min(max(v, 0), 1) * 255)

    for n, layer in enumerate(LAYERS):
        draw_nested_outlines(draw, layer, t, n, grey)
        draw_foam(draw, layer, t, n)

    tone = np.asarray(image.resize((W, H), Image.Resampling.BOX)) / 255
    return dither(tone)


if __name__ == "__main__":
    palette = np.array(
        [[int(s[i : i + 2], 16) for i in (1, 3, 5)] + [255] for s in SHADES]
        + [[0] * 4],
        np.uint8,
    )
    clear = (np.arange(H)[:, None] - (H - FADE)) / (FADE - 1) > THRESHOLD
    block = np.ones((SCALE, SCALE), np.uint8)
    frames = [
        Image.fromarray(
            palette[np.kron(np.where(clear, len(SHADES), frame(n / FRAMES)), block)]
        )
        for n in range(FRAMES)
    ]
    assets = Path(__file__).resolve().parent.parent / "assets"
    frames[0].save(
        assets / "waves.webp",
        save_all=True,
        append_images=frames[1:],
        duration=MS,
        loop=0,
        lossless=True,
        quality=100,
        method=6,
    )
    frames[0].save(assets / "waves-still.png", optimize=True)
