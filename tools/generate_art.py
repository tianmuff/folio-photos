"""Renders the 15 original album artworks into assets/images/*.webp.

Usage:
    python tools/generate_art.py            # render everything
    python tools/generate_art.py coast-2    # render selected scene(s)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from artlib import Art, C, smoothstep, mixc, draw_sun_disc, glow_dots, blob_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "images")
RAW = os.path.join(ROOT, "raw", "preview")
os.makedirs(OUT, exist_ok=True)
os.makedirs(RAW, exist_ok=True)


# ────────────────────────────────────────────────────────────────
# Small reusable painterly helpers
# ────────────────────────────────────────────────────────────────
def wobble_ridge(art, base, amp, freq=1.0, phase=0.0, amp2=0.0, freq2=2.3, phase2=0.0, seed=0, n=None, noise_amp=0.018):
    n = n or art.w
    xs = np.linspace(0.0, 1.0, n, dtype=np.float32)
    nb = art.noise1d(seed + 901, 4, 3, 0.55, n)
    y = base + amp * np.sin(xs * freq * math.tau + phase) + amp2 * np.sin(xs * freq2 * math.tau + phase2) + nb * noise_amp
    return y.astype(np.float32)


def foam_band(art, yline, col="#f4eadb", width=0.008, offset=0.0, strength=0.85, seed=0, breakup=0.45, blur=0.0, alpha_floor=0.25):
    """A soft, broken foam ribbon following a 1-D curve."""
    dy = art.Y - (yline[None, :] + offset)
    n = art.noise(seed + 711, 4, (8, 22), 0.6)
    n2 = art.noise(seed + 712, 3, (17, 40), 0.6)
    w = width * (0.55 + 0.9 * n2)
    core = np.exp(-(dy / np.maximum(1e-4, w)) ** 2)
    brk = (1.0 - breakup) + breakup * smoothstep(0.22, 0.72, n * 0.65 + n2 * 0.35)
    a = np.clip(core * brk * strength, 0.0, 1.0)
    if blur > 0:
        a = art.blur(a, blur)
    art.over(col, a)
    return a


def add_soft_reflection(art, cx, cy, rx, ry, col, intensity=0.35):
    art.add_glow(cx, cy, rx, ry, col, intensity, 1.4)


def birds(art, pts, col="#fff2dc", alpha=0.65, scale=1.0):
    def draw(d, w, h, layer):
        c = tuple(int(v * 255) for v in C(col)) + (int(alpha * 255),)
        for i, (x, y, s) in enumerate(pts):
            px, py = x * w, y * h
            sz = s * scale * min(w, h) * 0.022
            lw = max(1, int(round(min(w, h) * 0.0022 * max(0.6, scale))))
            for flip in (-1, 1):
                # curved wing built from two strokes
                midx = px + flip * sz * 0.55
                midy = py - sz * 0.28
                endx = px + flip * sz
                endy = py + sz * 0.1
                d.line([(px, py), (midx, midy)], fill=c, width=lw)
                d.line([(midx, midy), (endx, endy)], fill=c, width=max(1, lw - 1))
    art.overlay(draw, blur=0.6)


def mirror_reflection(art, horizon, wave=0.0045, wave_freq=6.0, blur_amt=0.35, tint="#0e2b3b",
                      tint_amt=0.22, brightness=0.8, per_channel=True):
    """Mirror everything above `horizon` into the water below with perspective compression + ripple wobble."""
    W, H = art.w, art.h
    hp = int(round(horizon * H))
    rows = np.arange(H, dtype=np.float32)
    src_rows = hp - (rows - hp) * (hp / max(1, H - hp))
    t = np.clip((rows - hp) / max(1, H - hp), 0.0, 1.0)
    src = art.img.copy()
    xline = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    wave_y = wave * H * np.sin(xline * math.tau * 2.1 + t[:, None] * wave_freq) * (0.25 + 0.75 * t[:, None])
    yy = np.clip(np.rint(src_rows[:, None] - wave_y).astype(int), 0, max(0, hp - 1))
    xx = art.X + wave * 0.55 * np.sin(t[:, None] * 19.0 + xline * 7.0) * np.maximum(0.15, t[:, None])
    xx = np.clip(np.rint(xx * (W - 1)).astype(int), 0, W - 1)
    xx = np.broadcast_to(xx, (H, W))
    refl = src[yy, xx]
    refl_b = art.blur(refl, max(0.8, 2.2 * min(W, H) / 1000.0) / min(W, H) * 2.0) if blur_amt > 0 else refl
    mixb = np.clip(blur_amt * (0.35 + 0.65 * t)[:, None], 0.0, 1.0)[..., None]
    refl = refl * (1.0 - mixb) + refl_b * mixb
    refl = refl * brightness
    refl = refl * (1.0 - tint_amt) + C(tint)[None, None, :] * tint_amt
    mask = smoothstep(horizon - 0.0015, horizon + 0.0015, art.Y)
    art.img = art.img * (1.0 - mask[..., None]) + refl * mask[..., None]


def water_streaks(art, horizon, seed=1, count=120, col_light="#f4dcc4", col_dark="#07131f", y_end=1.0, alpha_light=60, alpha_dark=90, min_len=30, max_len=210):
    rng = np.random.default_rng(art.seed * 313 + seed + 11)
    w, h = art.w, art.h
    y0 = horizon * h

    def draw(d, w, h, layer):
        for _ in range(count):
            ty = rng.random() ** 0.8
            y = y0 + (y_end * h - y0) * ty
            depth = (y - y0) / max(1.0, y_end * h - y0)
            x = rng.uniform(-0.05, 1.0) * w
            ln = rng.uniform(min_len, max_len) * (0.35 + depth)
            light = rng.random() < 0.48
            c = C(col_light if light else col_dark)
            a = int(rng.uniform(alpha_light if light else alpha_dark * 0.5, alpha_light if light else alpha_dark) * (0.45 + 0.55 * depth))
            lw = max(1, int(round(rng.uniform(1.0, 3.2) * (0.5 + depth))))
            d.line([(x, y), (x + ln, y + rng.uniform(-2.5, 2.5))], fill=tuple(int(v * 255) for v in c) + (a,), width=lw)

    art.overlay(draw, blur=1.4)


def shot_noise_poly(d, x_center, base_y, width, height, n=6, jitter=0.3, rng=None, fill=(10, 20, 25, 255), overhang=0.2):
    """A ragged polygonal boulder-ish shape."""
    rng = rng or np.random.default_rng(1)
    left = x_center - width / 2
    pts = [(left - width * overhang, base_y)]
    for i in range(n):
        t = i / (n - 1)
        x = left + width * t + rng.uniform(-jitter, jitter) * width / n
        # domed top profile
        dome = math.sin(t * math.pi) ** 0.7
        y = base_y - height * dome * (1 + rng.uniform(-jitter, jitter) * 0.45)
        pts.append((x, y))
    pts.append((left + width + width * overhang, base_y))
    d.polygon(pts, fill=fill)


def grass_and_flowers(art, y_start, y_end, seed=0, palette=("#e95528", "#f5cf7d", "#f7eee0", "#9182bd"), count=120, grass_count=560, col_grass=("#1c3b2c", "#4e6b4a", "#c7a56b"), flower_scale=1.0):
    rng = np.random.default_rng(art.seed * 555 + seed + 9)
    w, h = art.w, art.h

    def draw(d, w, h, layer):
        # grass blades
        for _ in range(grass_count):
            x = rng.uniform(0, 1) * w
            depth = rng.random() ** 0.8
            y = (y_start + (y_end - y_start) * depth) * h
            length = (0.012 + 0.05 * depth) * h * rng.uniform(0.45, 1.15)
            lean = rng.uniform(-0.5, 0.5) * length
            gc = C(col_grass[rng.integers(0, len(col_grass))])
            alpha = int(rng.uniform(80, 190))
            c = tuple(int(v * 255) for v in gc) + (alpha,)
            lw = max(1, int(round((1 + depth * 2.2) * min(w, h) / 900)))
            d.line([(x, y), (x + lean * 0.4, y - length * 0.55), (x + lean, y - length)], fill=c, width=lw, joint="curve")
        # flowers as little clusters of dots / petals
        for _ in range(count):
            depth = rng.random() ** 0.85
            x = rng.uniform(0.02, 0.98) * w
            y = (y_start + (y_end - y_start) * depth) * h
            size = (2.0 + 5.2 * depth) * flower_scale * min(w, h) / 1000
            col = C(palette[rng.integers(0, len(palette))])
            alpha = int(rng.uniform(150, 245))
            c = tuple(int(v * 255) for v in col) + (alpha,)
            stem_h = rng.uniform(12, 34) * depth * min(w, h) / 1000
            stem = (30, 60, 40, 160)
            d.line([(x, y), (x + rng.uniform(-4, 4), y - stem_h)], fill=stem, width=max(1, int(1 + depth * 1.5)))
            petals = rng.integers(4, 7)
            for p in range(petals):
                ang = p / petals * math.tau + rng.uniform(0, 0.4)
                px = x + math.cos(ang) * size * 0.9
                py = y - stem_h + math.sin(ang) * size * 0.65
                d.ellipse([px - size * 0.72, py - size * 0.58, px + size * 0.72, py + size * 0.58], fill=c)
            center = (int(255 * 0.96), int(210 * 0.96), int(110 * 0.96), 255)
            d.ellipse([x - size * 0.48, y - stem_h - size * 0.42, x + size * 0.48, y - stem_h + size * 0.42], fill=center)

    art.overlay(draw, blur=0.7)


def road_with_markings(art, pts, width_fn, surface="#1d252a", edge_col="#f0e3cd", dash_col="#efc372",
                       edge_width=2.2, dash_every=0.055, dash_len=0.65, shade=True):
    """Draw a road ribbon along normalized centerline points with edges and center dashes."""
    pts = np.asarray(pts, dtype=np.float32)
    n = len(pts)
    px = pts[:, 0] * art.w
    py = pts[:, 1] * art.h
    # tangent & normals
    dx = np.gradient(px)
    dy = np.gradient(py)
    ln = np.sqrt(dx * dx + dy * dy) + 1e-6
    nx = -dy / ln
    ny = dx / ln
    half = np.array([width_fn(i / (n - 1)) for i in range(n)], dtype=np.float32)
    left = np.stack([px + nx * half, py + ny * half], axis=1)
    right = np.stack([px - nx * half, py - ny * half], axis=1)

    def draw_road(d, w, h, layer):
        poly = [tuple(p) for p in left] + [tuple(p) for p in right[::-1]]
        d.polygon(poly, fill=tuple(int(v * 255) for v in C(surface)) + (255,))
        # soft lighter sunlit stripe along one side for depth
        if shade:
            mid = np.stack([px + nx * half * 0.25, py + ny * half * 0.25], axis=1)
            hl = np.stack([px + nx * half * 0.95, py + ny * half * 0.95], axis=1)
            stripe = [tuple(p) for p in hl] + [tuple(p) for p in mid[::-1]]
            d.polygon(stripe, fill=(255, 196, 128, 26))

    art.overlay(draw_road, blur=0.5)

    # edges
    def draw_edges(d, w, h, layer):
        ec = tuple(int(v * 255) for v in C(edge_col)) + (205,)
        for side in (left, right):
            # variable width line
            for i in range(n - 1):
                t = i / max(1, n - 1)
                lw = max(1, int(round(edge_width * (1.35 - 0.85 * t))))
                if i % 2 == 0:
                    d.line([tuple(side[i]), tuple(side[i + 1])], fill=ec, width=lw)

    art.overlay(draw_edges, blur=0.45)

    # center dashes
    if dash_every and dash_every > 0:
        seg = np.sqrt(np.diff(px) ** 2 + np.diff(py) ** 2)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]

        def draw_dash(d, w, h, layer):
            dc = tuple(int(v * 255) for v in C(dash_col)) + (215,)
            pos = total * 0.04
            while pos < total * 0.94:
                end = min(total, pos + total * dash_every * dash_len)
                t0 = pos / total
                i0 = int(np.searchsorted(cum, pos)) - 1
                i1 = int(np.searchsorted(cum, end)) - 1
                i0 = max(0, min(n - 2, i0))
                i1 = max(0, min(n - 2, i1))
                lw = max(1, int(round(edge_width * 1.35 * (1.25 - 0.85 * t0))))
                d.line([(px[i0], py[i0]), (px[i1], py[i1])], fill=dc, width=lw)
                pos += total * dash_every

        art.overlay(draw_dash, blur=0.5)

    return px, py, nx, ny, half, ln


def gable_house(d, cx, base_y, wd, ht, wall, roof, trim="#f1e6d2", lit_ratio=0.7, rng=None, windows=2, door=True, roof_h=None, glow_windows=True):
    """Draw a front-facing gabled cabin at pixel coordinates."""
    rng = rng or np.random.default_rng(1)
    wall_c = tuple(int(v * 255) for v in C(wall)) + (255,)
    wall_dark = tuple(int(v * 255) for v in C(wall) * 0.72) + (255,)
    roof_c = tuple(int(v * 255) for v in C(roof)) + (255,)
    roof_dark = tuple(int(v * 255) for v in C(roof) * 0.72) + (255,)
    trim_c = tuple(int(v * 255) for v in C(trim)) + (255,)
    x0, x1 = cx - wd / 2, cx + wd / 2
    eave_y = base_y - ht
    peak_y = eave_y - (roof_h if roof_h is not None else ht * 0.68)
    # wall
    d.rectangle([x0, eave_y, x1, base_y], fill=wall_c)
    # shaded right third
    d.rectangle([x0 + wd * 0.68, eave_y, x1, base_y], fill=wall_dark)
    # corner boards
    d.rectangle([x0, eave_y, x0 + wd * 0.07, base_y], fill=trim_c)
    d.rectangle([x1 - wd * 0.07, eave_y, x1, base_y], fill=trim_c)
    # roof gable
    over = wd * 0.11
    d.polygon([(x0 - over, eave_y + ht * 0.03), (cx, peak_y), (x1 + over, eave_y + ht * 0.03)], fill=roof_c)
    d.polygon([(cx, peak_y), (x1 + over, eave_y + ht * 0.03), (cx + wd * 0.12, eave_y + ht * 0.03)], fill=roof_dark)
    # eave trim
    d.line([(x0 - over, eave_y + ht * 0.03), (x1 + over, eave_y + ht * 0.03)], fill=trim_c, width=max(2, int(wd * 0.035)))
    # little attic window
    aw = wd * 0.11
    d.rectangle([cx - aw / 2, eave_y - ht * 0.20, cx + aw / 2, eave_y - ht * 0.07], fill=trim_c)
    lc = (255, 205, 115, 255)
    d.rectangle([cx - aw * 0.30, eave_y - ht * 0.18, cx + aw * 0.30, eave_y - ht * 0.09], fill=lc)
    # windows + door
    cols = windows
    usable = wd * 0.66
    gap = usable / cols
    win_w = gap * 0.52
    win_h = ht * 0.30
    win_y = eave_y + ht * 0.30
    warm = (255, 206, 118, 255)
    warm_dark = (232, 158, 82, 255)
    for i in range(cols):
        wx = x0 + wd * 0.17 + gap * (i + 0.5)
        if door and cols >= 2 and i == (cols // 2):
            # central door replaces one window
            dw = win_w * 0.9
            dh = ht * 0.58
            d.rectangle([wx - dw / 2 - 2, base_y - dh - 2, wx + dw / 2 + 2, base_y], fill=trim_c)
            d.rectangle([wx - dw / 2, base_y - dh, wx + dw / 2, base_y], fill=(38, 46, 52, 255))
            if rng.random() < lit_ratio:
                d.rectangle([wx - dw * 0.28, base_y - dh * 0.84, wx + dw * 0.28, base_y - dh * 0.56], fill=warm)
            continue
        d.rectangle([wx - win_w / 2 - 3, win_y - 3, wx + win_w / 2 + 3, win_y + win_h + 3], fill=trim_c)
        if rng.random() < lit_ratio:
            d.rectangle([wx - win_w / 2, win_y, wx + win_w / 2, win_y + win_h], fill=warm)
            d.rectangle([wx - win_w / 2, win_y + win_h * 0.56, wx + win_w / 2, win_y + win_h], fill=warm_dark)
        else:
            d.rectangle([wx - win_w / 2, win_y, wx + win_w / 2, win_y + win_h], fill=(30, 44, 62, 255))
        # mullions
        mw = max(1, int(wd * 0.02))
        d.line([(wx, win_y), (wx, win_y + win_h)], fill=trim_c, width=mw)
        d.line([(wx - win_w / 2, win_y + win_h * 0.5), (wx + win_w / 2, win_y + win_h * 0.5)], fill=trim_c, width=mw)
    # roof highlight from sky glow
    d.line([(x0 - over, eave_y + ht * 0.03), (cx, peak_y)], fill=(255, 210, 165, 150), width=max(1, int(wd * 0.025)))


# ────────────────────────────────────────────────────────────────
# 01 · 向海而行 (hero-main, 4:5)
# ────────────────────────────────────────────────────────────────
def scene_hero_main():
    W, H = 1200, 1500
    art = Art(W, H, seed=11)
    horizon = 0.52
    sun_x, sun_y = 0.345, 0.478

    art.sky(
        [(0.0, "#121f35"), (0.18, "#223a52"), (0.34, "#5d5a6e"), (0.45, "#b97262"),
         (0.50, "#f0a064"), (horizon, "#ffd08c"), (1.0, "#ffd08c")],
        sun=(sun_x, sun_y - 0.01), sun_col="#ffae58", sun_intensity=1.15,
    )
    art.clouds(2, "#344862", "#ffb378", sun=(sun_x, 0.45), coverage=0.53, softness=0.12,
               strength=0.86, base=(3.2, 2.4), y_fade=(0.04, 0.515), aspect=W / H)
    art.clouds(7, "#4a3d54", "#ffc897", sun=(sun_x, 0.47), coverage=0.60, softness=0.08,
               strength=0.62, base=(5.2, 3.1), y_fade=(0.25, 0.518), aspect=W / H)
    draw_sun_disc(art, sun_x, sun_y, 0.052, "#fff6de", "#ffab52", 1.1)

    # thin warm veil across the low sun
    def draw_veil(d, w, h, layer):
        for i, (y, hh, a) in enumerate([(0.488, 0.007, 58), (0.503, 0.005, 46), (0.468, 0.004, 34)]):
            pts = []
            for k in range(41):
                x = k / 40
                pts.append((x * w, (y + 0.008 * math.sin(x * 5.2 + i * 1.7) - 0.02 * x) * h))
            for k in range(40, -1, -1):
                x = k / 40
                pts.append((x * w, (y + hh + 0.007 * math.sin(x * 4.1 + i) - 0.02 * x) * h))
            d.polygon(pts, fill=(238, 152, 112, a))
    art.overlay(draw_veil, blur=7)

    # distant sea stacks (hazy, small)
    art.paint_poly([(0.50, horizon + 0.015), (0.515, 0.495), (0.535, 0.502), (0.552, 0.492), (0.566, horizon + 0.015)],
                   "#473f4c", "#3a3a48", seed=3, tex=0.12, haze="#ffc28c", haze_amt=0.55)
    # main sea stacks
    stackA = [(0.625, 0.575), (0.638, 0.49), (0.662, 0.44), (0.684, 0.375), (0.702, 0.335),
              (0.724, 0.352), (0.74, 0.412), (0.764, 0.44), (0.782, 0.515), (0.795, 0.575)]
    stackB = [(0.835, 0.575), (0.846, 0.51), (0.862, 0.468), (0.878, 0.452), (0.894, 0.48),
              (0.91, 0.52), (0.922, 0.575)]
    stackC = [(0.545, 0.57), (0.557, 0.535), (0.575, 0.522), (0.59, 0.542), (0.60, 0.57)]
    art.paint_poly(stackC, "#2f3c42", "#1c282f", seed=5, tex=0.18, light_col="#cf8d5f", shadow_col="#1a2730", light_x=0.1,
                   rim_col="#ffc283", rim_strength=0.4, rim_px=2, rim_blur=1.2, edge_side="left")
    art.paint_poly(stackB, "#24353b", "#0e1c22", seed=6, tex=0.22, light_col="#a56b4b", shadow_col="#0f2028", light_x=0.1,
                   rim_col="#ffbd7c", rim_strength=0.55, rim_px=3, rim_blur=1.6, edge_side="left")
    art.paint_poly(stackA, "#22343a", "#0b171d", seed=7, tex=0.24, light_col="#b87952", shadow_col="#0c1b22", light_x=0.08,
                   rim_col="#ffc282", rim_strength=0.66, rim_px=4, rim_blur=1.8, edge_side="left")
    # a few dark ledges / secondary rocks
    art.paint_poly([(0.60, 0.575), (0.612, 0.54), (0.64, 0.55), (0.652, 0.575)], "#17272e", "#0b171d", seed=8, tex=0.15, rim_col="#ffad6f", rim_strength=0.35, rim_px=2, edge_side="left")
    art.paint_poly([(0.79, 0.578), (0.80, 0.548), (0.825, 0.555), (0.84, 0.578)], "#17272e", "#0b171d", seed=9, tex=0.15, rim_col="#ffad6f", rim_strength=0.3, rim_px=2, edge_side="left")

    # low mist at the base of the far stacks
    art.fog_band(cy=horizon + 0.012, height=0.022, col="#ffd0a0", strength=0.4, seed=4)

    # ocean
    art.water(horizon,
              [(0.0, "#e2a270"), (0.08, "#3d7479"), (0.3, "#1f5660"), (0.62, "#103540"), (1.0, "#061920")],
              seed=21, sun_x=sun_x, sun_col="#ffc476", glint=0.95, wave_amp=0.2, streak_base=(3.0, 16))

    # sea stack reflections
    def draw_stack_reflections(d, w, h, layer):
        for poly, a in [(stackA, 105), (stackB, 90), (stackC, 60)]:
            rp = [(x * w, (2 * (horizon + 0.01) - y) * h + 10) for x, y in poly]
            rp = [(x, min(y, 0.72 * h)) for x, y in rp]
            d.polygon(rp, fill=(8, 20, 25, a))
    art.overlay(draw_stack_reflections, blur=9)

    # dark sand foreground with wet reflections
    xs = np.linspace(0, 1, W, dtype=np.float32)
    shore = 0.805 + 0.036 * np.sin(xs * math.tau * 1.15 + 0.9) + 0.014 * np.sin(xs * math.tau * 3.1 + 0.3) - 0.022 * xs
    shore = shore[None, :]
    sand_mask = smoothstep(-0.004, 0.004, art.Y - shore)
    sand_depth = np.clip((art.Y - shore) / 0.19, 0.0, 1.0)
    sand = C("#1b292b")[None, None, :] * (1.0 - sand_depth[..., None]) + C("#070c0e")[None, None, :] * sand_depth[..., None]
    # sky reflections on wet sand
    warm_x = np.exp(-((art.X - sun_x) / 0.16) ** 2)
    warm_y = np.exp(-((art.Y - 0.875) / 0.15) ** 2)
    sand = sand + (warm_x * warm_y * 0.82)[..., None] * C("#d18452")[None, None, :]
    sand = sand + (warm_x * np.exp(-((art.Y - 0.84) / 0.05) ** 2) * 0.38)[..., None] * C("#ffd192")[None, None, :]
    cool_x = (np.exp(-((art.X - 0.05) / 0.22) ** 2) + np.exp(-((art.X - 0.82) / 0.18) ** 2))
    sand = sand + (cool_x * np.exp(-((art.Y - 0.86) / 0.10) ** 2) * 0.25)[..., None] * C("#3b646d")[None, None, :]
    wet_n = art.noise(31, 4, (4, 22), 0.58)
    sand = sand * (0.86 + 0.28 * wet_n[..., None])
    art.img = art.img * (1.0 - sand_mask[..., None] * 0.97) + sand * sand_mask[..., None] * 0.97

    # foam lines
    foam_band(art, shore[0] + 0.0, col="#f7eddc", width=0.0062, strength=0.86, seed=41, breakup=0.35)
    foam_band(art, shore[0] - 0.024, col="#f4e8d6", width=0.009, strength=0.58, seed=42, breakup=0.62)
    foam_band(art, shore[0] - 0.058, col="#f2e3d0", width=0.006, strength=0.36, seed=43, breakup=0.7)
    # wet glint on foam
    art.add_glow(sun_x, 0.82, 0.3, 0.035, "#ffcf8a", 0.28, 1.6)

    # dark rock foreground left bottom & right bottom for framing
    art.paint_poly([(-0.05, 0.94), (0.06, 0.905), (0.16, 0.925), (0.25, 0.985), (0.27, 1.05), (-0.05, 1.05)],
                   "#1b2a2c", "#070c0e", seed=51, tex=0.25, light_col="#7a5a48", shadow_col="#0a1316", light_x=0.25,
                   rim_col="#d99b69", rim_strength=0.35, rim_px=3, rim_blur=2.0, edge_side="top")
    art.paint_poly([(0.88, 0.93), (0.985, 0.895), (1.06, 0.945), (1.06, 1.05), (0.82, 1.05), (0.83, 0.98)],
                   "#172528", "#060b0d", seed=52, tex=0.25, light_col="#6e5446", shadow_col="#081115", light_x=0.25,
                   rim_col="#d29464", rim_strength=0.3, rim_px=3, rim_blur=2.0, edge_side="top")

    # traveler figure in mustard raincoat
    cx = 0.362 * W
    feet = 0.882 * H
    ph = 0.172 * H
    hood_cy = feet - 0.855 * ph
    hood_rx, hood_ry = 0.145 * ph, 0.155 * ph
    shoulder_y = feet - 0.70 * ph
    hem_y = feet - 0.21 * ph
    sh_half = 0.21 * ph
    hem_half = 0.30 * ph
    coat = "#e6a03a"
    coat_hi = "#ffd07a"
    coat_sh = "#a56829"
    pack = "#1f5458"
    pack_hi = "#3c8184"

    # reflection + contact shadow
    def draw_fig_reflection(d, w, h, layer):
        d.ellipse([cx - 0.42 * ph, feet - 0.02 * ph, cx + 0.42 * ph, feet + 0.055 * ph], fill=(4, 8, 10, 150))
        # blurred mirrored coat
        mirror = [(cx - hem_half, feet + 8), (cx + hem_half, feet + 8),
                  (cx + sh_half, feet + 0.40 * ph), (cx - sh_half, feet + 0.40 * ph)]
        d.polygon(mirror, fill=(176, 108, 42, 88))
        rc_y = feet + 0.42 * ph
        d.ellipse([cx - hood_rx, rc_y - hood_ry, cx + hood_rx, rc_y + hood_ry], fill=(196, 128, 54, 70))
        # warm wet highlight trace
        d.line([(cx - 0.06 * ph, feet + 0.06 * ph), (cx - 0.10 * ph, feet + 0.30 * ph)], fill=(255, 197, 116, 95), width=7)
    art.overlay(draw_fig_reflection, blur=9)

    def draw_traveler(d, w, h, layer):
        rng = np.random.default_rng(77)
        # legs & boots
        for s in (-1, 1):
            lx = cx + s * 0.105 * ph
            d.rounded_rectangle([lx - 0.052 * ph, hem_y - 8, lx + 0.052 * ph, feet + 2], radius=10, fill=(22, 28, 32, 255))
            d.rounded_rectangle([lx - 0.068 * ph, feet - 0.045 * ph, lx + 0.068 * ph + s * 4, feet + 10], radius=10, fill=(12, 16, 18, 255))
            # sole highlight from sunset
            d.line([(lx - 0.062 * ph, feet + 3), (lx - 0.02 * ph, feet + 3)], fill=(128, 94, 70, 160), width=3)
        # coat body
        body = [(cx - sh_half, shoulder_y), (cx + sh_half, shoulder_y),
                (cx + hem_half, hem_y - 6), (cx + hem_half * 0.92, hem_y + 8),
                (cx - hem_half * 0.92, hem_y + 8), (cx - hem_half, hem_y - 6)]
        d.polygon(body, fill=tuple(int(v * 255) for v in C(coat)) + (255,))
        # shaded right side
        sh = [(cx + sh_half * 0.28, shoulder_y + 2), (cx + sh_half, shoulder_y),
              (cx + hem_half, hem_y - 6), (cx + hem_half * 0.92, hem_y + 8), (cx + hem_half * 0.25, hem_y + 8)]
        d.polygon(sh, fill=tuple(int(v * 255) for v in C(coat_sh)) + (185,))
        # sunset rim along left edge
        rim = [(cx - sh_half, shoulder_y + 2), (cx - sh_half * 0.7, shoulder_y + 4), (cx - hem_half * 0.74, hem_y + 4), (cx - hem_half, hem_y - 4)]
        d.polygon(rim, fill=tuple(int(v * 255) for v in C(coat_hi)) + (205,))
        # sleeve hints
        for s in (-1, 1):
            d.polygon([(cx + s * sh_half * 0.98, shoulder_y + 8), (cx + s * (sh_half + 0.055 * ph), shoulder_y + 0.16 * ph),
                       (cx + s * (hem_half + 0.02 * ph), hem_y - 0.10 * ph), (cx + s * hem_half * 0.92, hem_y - 0.14 * ph),
                       (cx + s * sh_half * 0.62, shoulder_y + 0.14 * ph)],
                      fill=tuple(int(v * 255) for v in C(coat_sh if s > 0 else "#d18f31")) + (255,))
        # waist seam
        d.line([(cx - hem_half * 0.86, hem_y - 0.20 * ph), (cx + hem_half * 0.86, hem_y - 0.20 * ph)], fill=(134, 84, 36, 120), width=4)
        # small teal backpack
        px0, px1 = cx - 0.155 * ph, cx + 0.155 * ph
        py0, py1 = shoulder_y + 0.085 * ph, shoulder_y + 0.36 * ph
        d.rounded_rectangle([px0, py0, px1, py1], radius=int(0.06 * ph), fill=tuple(int(v * 255) for v in C(pack)) + (255,))
        d.rounded_rectangle([px1 - 0.075 * ph, py0 + 4, px1 - 2, py1 - 4], radius=int(0.04 * ph), fill=(17, 60, 65, 170))
        d.polygon([(px0 + 3, py0 + 8), (px0 + 0.07 * ph, py0 + 6), (px0 + 0.07 * ph, py1 - 8), (px0 + 3, py1 - 12)], fill=tuple(int(v * 255) for v in C(pack_hi)) + (150,))
        d.rounded_rectangle([cx - 0.11 * ph, py0 - 0.10 * ph, cx - 0.055 * ph, py0 + 6], radius=4, fill=(130, 88, 44, 255))
        d.rounded_rectangle([cx + 0.055 * ph, py0 - 0.10 * ph, cx + 0.11 * ph, py0 + 6], radius=4, fill=(130, 88, 44, 255))
        # pack pocket & buckle
        d.rounded_rectangle([cx - 0.105 * ph, py0 + 0.14 * ph, cx + 0.105 * ph, py1 - 0.045 * ph], radius=int(0.03 * ph), fill=(28, 74, 78, 255))
        d.rectangle([cx - 0.018 * ph, py0 + 0.14 * ph, cx + 0.018 * ph, py0 + 0.19 * ph], fill=(242, 208, 140, 255))
        # hood
        d.ellipse([cx - hood_rx, hood_cy - hood_ry, cx + hood_rx, hood_cy + hood_ry], fill=tuple(int(v * 255) for v in C(coat)) + (255,))
        # hood shadow lower + right
        d.pieslice([cx - hood_rx, hood_cy - hood_ry, cx + hood_rx, hood_cy + hood_ry], start=-20, end=100, fill=tuple(int(v * 255) for v in C(coat_sh)) + (160,))
        # hood highlight cap on left
        d.arc([cx - hood_rx + 3, hood_cy - hood_ry + 3, cx + hood_rx - 3, hood_cy + hood_ry - 3], start=118, end=235, fill=tuple(int(v * 255) for v in C(coat_hi)) + (230,), width=10)
        # paint loose coat folds
        for k in range(5):
            fx = cx + rng.uniform(-0.7, 0.65) * hem_half
            fy0 = shoulder_y + rng.uniform(0.3, 0.42) * (hem_y - shoulder_y)
            fy1 = hem_y - rng.uniform(0.04, 0.2) * ph
            d.line([(fx, fy0), (fx + rng.uniform(-10, 10), fy1)], fill=(120, 76, 32, 70), width=3)

    art.overlay(draw_traveler, blur=0.55)

    # flying birds near the light
    birds(art, [(0.19, 0.36, 0.7), (0.245, 0.325, 0.55), (0.275, 0.355, 0.42), (0.455, 0.30, 0.55), (0.50, 0.33, 0.36)], col="#ffebd2", alpha=0.62, scale=0.9)

    return art.save(os.path.join(OUT, "hero-main.webp"), quality=88,
                    preview=os.path.join(RAW, "hero-main.jpg"),
                    grain=0.014, vignette=0.36, bloom=0.3, bloom_thresh=0.72, contrast=1.07,
                    saturation=1.1, temperature=0.012)


# ────────────────────────────────────────────────────────────────
# 02 · 沿海公路 (hero-wide, 16:9)
# ────────────────────────────────────────────────────────────────
def scene_hero_wide():
    W, H = 1600, 900
    art = Art(W, H, seed=22)
    horizon = 0.455
    sun_x, sun_y = 0.205, 0.415

    art.sky([(0.0, "#13243e"), (0.2, "#2b4e69"), (0.36, "#7d6975"), (0.43, "#dc8966"), (horizon, "#ffd08c"), (1, "#ffd08c")],
            sun=(sun_x, sun_y), sun_col="#ffab55", sun_intensity=1.15)
    art.clouds(3, "#344965", "#ffb77c", sun=(sun_x, 0.42), coverage=0.50, softness=0.13, strength=0.9,
               base=(3.3, 2.3), y_fade=(0.0, 0.468), aspect=W / H)
    art.clouds(9, "#56425a", "#ffd0a0", sun=(sun_x, 0.44), coverage=0.60, softness=0.08, strength=0.55,
               base=(5.5, 3.0), y_fade=(0.18, 0.47), aspect=W / H)
    draw_sun_disc(art, sun_x, sun_y, 0.040, "#fff5dc", "#ffac55", 1.1)

    # distant headlands on the right
    far = art.ridge_line(0.425, 0.038, seed=4, rough=0.55, peaks=[(0.93, 0.095, 0.11), (0.78, 0.04, 0.06)], freq=2.4)
    art.ridge(far, "#3c4f62", "#6a7582", seed=4, light_col="#8b7d86", shadow_col="#38485c", light_x=0.2,
              haze="#ffad7b", haze_amt=0.52, texture=0.1, bottom=horizon + 0.02)
    far2 = art.ridge_line(0.448, 0.034, seed=5, rough=0.55, peaks=[(0.86, 0.075, 0.085), (0.70, 0.035, 0.06), (0.99, 0.06, 0.06)], freq=3.1)
    art.ridge(far2, "#243b4b", "#162d3a", seed=5, light_col="#b57f68", shadow_col="#122531", light_x=0.2,
              haze="#ffb482", haze_amt=0.22, texture=0.16, bottom=horizon + 0.025)

    # sea
    art.water(horizon, [(0.0, "#f6bd82"), (0.07, "#5b9898"), (0.3, "#236470"), (0.7, "#0f3b48"), (1.0, "#07212c")],
              seed=31, sun_x=sun_x, sun_col="#ffce86", glint=1.0, wave_amp=0.2, streak_base=(3.6, 24))
    # tiny sea stacks at right
    art.paint_poly([(0.655, 0.505), (0.672, 0.43), (0.69, 0.405), (0.708, 0.447), (0.722, 0.505)],
                   "#1d3038", "#0d1b22", seed=7, tex=0.18, light_col="#b67652", shadow_col="#102028", light_x=0.1,
                   rim_col="#ffc180", rim_strength=0.5, rim_px=2, rim_blur=1.2, edge_side="left")
    art.paint_poly([(0.74, 0.508), (0.753, 0.462), (0.767, 0.475), (0.78, 0.508)],
                   "#1d3038", "#0d1b22", seed=8, tex=0.18, rim_col="#ffc180", rim_strength=0.42, rim_px=2, edge_side="left")
    # mist along horizon
    art.fog_band(cy=horizon + 0.008, height=0.018, col="#ffd0a0", strength=0.34, seed=6)

    # main left cliff plateau
    cliff_pts = [(-0.03, 0.575), (0.07, 0.535), (0.16, 0.548), (0.25, 0.575), (0.35, 0.59),
                 (0.45, 0.60), (0.535, 0.598), (0.60, 0.622), (0.638, 0.67), (0.625, 0.72),
                 (0.67, 0.78), (0.72, 0.86), (0.76, 0.96), (0.77, 1.05), (-0.03, 1.05)]
    art.paint_poly(cliff_pts, "#3f5745", "#0d1f1e", seed=41, tex=0.2, light_col="#a98759", shadow_col="#112826", light_x=0.22,
                   rim_col="#ffbe7b", rim_strength=0.62, rim_px=4, rim_blur=2.2, edge_side="top", noise_base=(12, 7))
    # vertical cliff face on the right edge (rock striations)
    cliff_face = [(0.60, 0.622), (0.638, 0.67), (0.625, 0.72), (0.67, 0.78), (0.72, 0.86), (0.76, 0.96), (0.77, 1.05),
                  (0.63, 1.05), (0.60, 0.9), (0.585, 0.78), (0.565, 0.68)]
    art.paint_poly(cliff_face, "#2a3a38", "#0b1718", seed=42, tex=0.28, light_col="#9c6e50", shadow_col="#0c1b1c", light_x=0.15,
                   rim_col="#ffb06f", rim_strength=0.45, rim_px=3, rim_blur=1.8, edge_side="left", noise_base=(8, 18))
    # soften seam where two land shapes meet
    art.fog_band(cy=0.74, height=0.03, col="#7f8a80", strength=0.12, seed=43)

    # grass texture tufts on the plateau
    rng = np.random.default_rng(411)
    def draw_tufts(d, w, h, layer):
        for _ in range(170):
            x = rng.uniform(0.0, 0.62)
            # keep above cliff polygon bottom region
            ymin = 0.60 + 0.07 * x
            y = rng.uniform(ymin + 0.012, min(0.96, ymin + 0.30))
            length = rng.uniform(0.012, 0.04) * h
            c = (rng.integers(20, 90), rng.integers(56, 110), rng.integers(42, 80), int(rng.uniform(80, 170)))
            col = C("#9f8459") if rng.random() < 0.28 else C("#214232")
            cc = tuple(int(v * 255) for v in col) + (int(rng.uniform(70, 150)),)
            d.line([(x * w, y * h), (x * w + rng.uniform(-0.01, 0.012) * w, (y - length / h) * h)], fill=cc, width=int(rng.integers(2, 5)))
    art.overlay(draw_tufts, blur=0.7)

    # winding coastal road
    def bez(p0, p1, p2, p3, n=36):
        t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        return ((1 - t) ** 3) * np.array(p0) + 3 * ((1 - t) ** 2) * t * np.array(p1) + 3 * (1 - t) * t * t * np.array(p2) + (t ** 3) * np.array(p3)

    seg1 = bez((0.02, 1.06), (0.20, 0.93), (0.36, 0.81), (0.235, 0.705), 45)
    seg2 = bez((0.235, 0.705), (0.165, 0.652), (0.30, 0.62), (0.41, 0.638), 38)
    seg3 = bez((0.41, 0.638), (0.475, 0.649), (0.505, 0.652), (0.545, 0.63), 24)
    road_pts = np.concatenate([seg1, seg2[1:], seg3[1:]], axis=0)

    def road_width(t):
        return 62.0 * (1.0 - t) ** 2.05 + 3.2

    road_with_markings(art, road_pts, road_width, surface="#1c2429", edge_col="#f3e5cd", dash_col="#ecba66",
                       edge_width=2.2, dash_every=0.055, dash_len=0.6)

    # roadside guardrail posts along seaward side
    n = len(road_pts)
    px = road_pts[:, 0] * W
    py = road_pts[:, 1] * H
    dx = np.gradient(px); dy = np.gradient(py)
    ln = np.sqrt(dx * dx + dy * dy) + 1e-6
    nx = -dy / ln; ny = dx / ln  # points toward lower/right side for this road direction

    def draw_rail(d, w, h, layer):
        for i in range(14, n - 8, 5):
            t = i / (n - 1)
            half = road_width(t)
            # choose the seaward (right-hand) side
            rx = px[i] + nx[i] * (half + 6)
            ry = py[i] + ny[i] * (half + 6)
            ph = 10 + 22 * (1 - t)
            c = (238, 224, 198, 205)
            d.rectangle([rx - 2, ry - ph, rx + 2.5, ry + 3], fill=(30, 36, 38, 220))
            d.rectangle([rx - 3, ry - ph, rx + 3, ry - ph + 4], fill=c)
        # faint warm guardrail line
        for i in range(14, n - 9, 2):
            t = i / (n - 1)
            half = road_width(t)
            rx0, ry0 = px[i] + nx[i] * (half + 7), py[i] + ny[i] * (half + 7)
            rx1, ry1 = px[i + 2] + nx[i + 2] * (half + 7), py[i + 2] + ny[i + 2] * (half + 7)
            d.line([(rx0, ry0 - 10 * (1 - t)), (rx1, ry1 - 10 * (1 - t))], fill=(226, 209, 182, 120), width=max(1, int(2 + 2 * (1 - t))))
    art.overlay(draw_rail, blur=0.5)

    # tiny vintage car driving away along the road
    ti = int(n * 0.64)
    cxp, cyp = px[ti], py[ti]
    # direction vector from tangent
    tx, ty = dx[ti] / ln[ti], dy[ti] / ln[ti]
    # car basis: forward = tangent (pointing up-right), side = normal
    sx, sy = nx[ti], ny[ti]
    c_half_len, c_half_wid = 17, 9.5

    def draw_car_shadow(d, w, h, layer):
        d.polygon([(cxp - tx * c_half_len - sx * c_half_wid * 1.25, cyp - ty * c_half_len - sy * c_half_wid * 1.25),
                   (cxp + tx * c_half_len - sx * c_half_wid * 1.25, cyp + ty * c_half_len - sy * c_half_wid * 1.25),
                   (cxp + tx * c_half_len + sx * c_half_wid * 1.25, cyp + ty * c_half_len + sy * c_half_wid * 1.25),
                   (cxp - tx * c_half_len + sx * c_half_wid * 1.25, cyp - ty * c_half_len + sy * c_half_wid * 1.25)],
                  fill=(0, 0, 0, 150))
    art.overlay(draw_car_shadow, blur=5)

    def draw_car(d, w, h, layer):
        def P(f, s):
            return (cxp + tx * f + sx * s, cyp + ty * f + sy * s)
        # body
        body = [P(-c_half_len, -c_half_wid), P(c_half_len, -c_half_wid), P(c_half_len + 2, c_half_wid), P(-c_half_len, c_half_wid)]
        d.polygon(body, fill=(214, 164, 96, 255))
        # roof/cabin
        cabin = [P(-c_half_len * 0.55, -c_half_wid * 0.78), P(c_half_len * 0.15, -c_half_wid * 0.72),
                 P(c_half_len * 0.28, c_half_wid * 0.72), P(-c_half_len * 0.55, c_half_wid * 0.78)]
        d.polygon(cabin, fill=(240, 212, 164, 255))
        # rear window (we're behind the car)
        rw = [P(-c_half_len * 0.42, -c_half_wid * 0.58), P(-c_half_len * 0.06, -c_half_wid * 0.56),
              P(-c_half_len * 0.06, c_half_wid * 0.56), P(-c_half_len * 0.42, c_half_wid * 0.58)]
        d.polygon(rw, fill=(30, 48, 58, 255))
        # wheels
        for sf in (-c_half_len * 0.58, c_half_len * 0.6):
            for ss in (-c_half_wid * 0.98, c_half_wid * 0.98):
                wxp, wyp = P(sf, ss)
                d.ellipse([wxp - 5, wyp - 5, wxp + 5, wyp + 5], fill=(14, 16, 18, 255))
        # warm rim light along top-left of car
        p0, p1 = P(-c_half_len, -c_half_wid), P(c_half_len, -c_half_wid)
        d.line([p0, p1], fill=(255, 225, 170, 220), width=3)
    art.overlay(draw_car, blur=0.5)

    # tail lights + headlight glow on road
    tl1 = (cxp - tx * c_half_len + sx * c_half_wid * 0.62, cyp - ty * c_half_len + sy * c_half_wid * 0.62)
    tl2 = (cxp - tx * c_half_len - sx * c_half_wid * 0.62, cyp - ty * c_half_len - sy * c_half_wid * 0.62)
    glow_dots(art, [(tl1[0] / W, tl1[1] / H, 0.0042, "#ff5c33", 1.0), (tl2[0] / W, tl2[1] / H, 0.0042, "#ff5c33", 1.0),
                    (tl1[0] / W, tl1[1] / H, 0.011, "#ff5a2e", 0.55), (tl2[0] / W, tl2[1] / H, 0.011, "#ff5a2e", 0.55),
                    ((cxp + tx * c_half_len) / W, (cyp + ty * c_half_len) / H, 0.016, "#ffe2a0", 0.7)], blur_frac=0.007, strength=1.15)
    # faint headlight wash on road ahead
    art.add_glow((cxp + tx * 46) / W, (cyp + ty * 46) / H, 0.07, 0.032, "#ffe0a6", 0.34, 1.6)

    # a couple of wind-blown pines on the far plateau edge
    xs_p = np.array([0.065, 0.085, 0.05, 0.11], dtype=np.float32)
    by_p = art.ridge_line(0.552, 0.006, seed=41, freq=3.0)[(xs_p * (W - 1)).astype(int)]
    art.pines(xs_p, by_p, [0.075, 0.094, 0.058, 0.062], [0.052, 0.062, 0.04, 0.042], "#122a28", seed=17, alpha=0.95,
              color_fn=lambda i, x: "#17332f" if i % 2 else "#0f2524")
    # sunset rim on pines
    def draw_pine_rim(d, w, h, layer):
        for x, by, ht in zip(xs_p, by_p, [0.075, 0.094, 0.058, 0.062]):
            pxp = x * w
            pyp = (by - ht * 0.92) * h
            d.line([(pxp, pyp + ht * h * 0.85), (pxp, pyp)], fill=(214, 148, 92, 90), width=3)
    art.overlay(draw_pine_rim, blur=1.2)

    # spray along cliff base
    def draw_spray(d, w, h, layer):
        rng2 = np.random.default_rng(88)
        for _ in range(90):
            t = rng2.random()
            x = (0.615 + 0.15 * t + rng2.uniform(-0.02, 0.02)) * w
            y = (0.68 + 0.24 * t + rng2.uniform(-0.03, 0.03)) * h
            rr = rng2.uniform(2, 9)
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(241, 233, 220, int(rng2.uniform(20, 80))))
    art.overlay(draw_spray, blur=5)

    birds(art, [(0.13, 0.27, 0.6), (0.18, 0.24, 0.5), (0.42, 0.30, 0.45), (0.47, 0.28, 0.38)], col="#ffedd6", alpha=0.6, scale=0.8)

    return art.save(os.path.join(OUT, "hero-wide.webp"), quality=88,
                    preview=os.path.join(RAW, "hero-wide.jpg"),
                    grain=0.013, vignette=0.3, bloom=0.28, bloom_thresh=0.72, contrast=1.07,
                    saturation=1.09, temperature=0.012)


# ────────────────────────────────────────────────────────────────
# 03 · 浪与礁石 (coast-1, 3:2)
# ────────────────────────────────────────────────────────────────
def scene_coast_1():
    W, H = 1500, 1000
    art = Art(W, H, seed=33)
    horizon = 0.36
    sun_x, sun_y = 0.16, 0.255

    art.sky([(0.0, "#12233a"), (0.14, "#22435b"), (0.26, "#6d6870"), (0.34, "#d58b63"), (horizon, "#ffcf8a"), (1, "#ffcf8a")],
            sun=(sun_x, sun_y), sun_col="#ffb25c", sun_intensity=1.05)
    art.clouds(4, "#30455f", "#ffb57b", sun=(sun_x, 0.3), coverage=0.5, softness=0.12, strength=0.86,
               base=(3.0, 2.2), y_fade=(0.0, 0.375), aspect=W / H)
    draw_sun_disc(art, sun_x, sun_y, 0.042, "#fff3d8", "#ffb25b", 0.95)

    # far sea
    art.water(horizon, [(0.0, "#f0b178"), (0.08, "#4e8f91"), (0.25, "#246873"), (0.6, "#0f4350"), (1, "#082833")],
              seed=51, sun_x=sun_x, sun_col="#ffd08a", glint=0.85, wave_amp=0.18, streak_base=(3.0, 22), calm=0.1)
    # distant rock stack at horizon
    art.paint_poly([(0.42, 0.385), (0.435, 0.325), (0.452, 0.305), (0.47, 0.338), (0.485, 0.385)],
                   "#314955", "#1d3340", seed=3, tex=0.18, haze="#ffc28c", haze_amt=0.32, rim_col="#ffc188", rim_strength=0.35, rim_px=2, edge_side="left")
    art.fog_band(cy=horizon + 0.006, height=0.016, col="#ffd2a2", strength=0.32, seed=5)

    # layered swells — back to front
    def fill_below(yline, c_top, c_bot, seed, depth_span, foam_col="#f5ebdb", foam_w=0.011, foam_str=0.85,
                   foam_off=-0.004, tex=0.15, light_x=0.16, light_col=None, shadow_col=None, alpha=1.0, foam_break=0.42):
        top = yline[None, :]
        dy = art.Y - top
        mask = smoothstep(-0.002, 0.002, dy) * alpha
        depth = np.clip(dy / depth_span, 0.0, 1.0)
        col = C(c_top)[None, None, :] * (1.0 - depth[..., None]) + C(c_bot)[None, None, :] * depth[..., None]
        if light_col and shadow_col:
            n0 = art.noise(seed + 200, 4, (6, 10), 0.6)
            side = np.exp(-((art.X - light_x) / 0.3) ** 2)
            lf = np.clip(side * (0.45 + 0.55 * n0), 0.0, 1.0) * (1.0 - depth * 0.6)
            col = col * (1.0 - 0.55 * lf[..., None]) + C(light_col)[None, None, :] * (0.55 * lf[..., None]) * 1.0
            col = col * (1.0 - 0.35 * depth[..., None]) + C(shadow_col)[None, None, :] * (0.35 * depth[..., None])
        if tex > 0:
            n1 = art.noise(seed + 201, 4, (4, 14), 0.58)
            n2 = art.noise(seed + 202, 4, (11, 26), 0.6)
            col = col * (1.0 + (n1 - 0.5) * tex * 2.0 + (n2 - 0.5) * tex * 1.1)[..., None]
        art.img = art.img * (1.0 - mask[..., None]) + col * mask[..., None]
        if foam_w > 0:
            foam_band(art, yline, col=foam_col, width=foam_w, offset=foam_off, strength=foam_str, seed=seed + 7, breakup=foam_break)
            # wispy lace trailing below crest
            l1 = yline + 0.018 + 0.010 * art.noise1d(seed + 211, 3, 6, 0.55)
            foam_band(art, l1, col=foam_col, width=foam_w * 0.55, offset=0.0, strength=foam_str * 0.45, seed=seed + 8, breakup=0.72)

    # swell 1 (far)
    y1 = wobble_ridge(art, 0.47, 0.045, 1.2, 0.4, 0.02, 3.1, 1.0, seed=61, noise_amp=0.018)
    fill_below(y1, "#4b8f92", "#17505c", 61, 0.22, foam_w=0.0065, foam_str=0.62, foam_off=-0.003, tex=0.14,
               light_col="#8ec6bd", shadow_col="#0e3a46", foam_break=0.5)
    # swell 2
    y2 = 0.60 - 0.105 * np.exp(-((np.linspace(0, 1, W) - 0.34) / 0.26) ** 2) + 0.035 * np.sin(np.linspace(0, 1, W) * math.tau * 1.15 + 1.4) + art.noise1d(65, 4, 3, 0.55) * 0.02
    fill_below(y2, "#6fb3ae", "#114452", 65, 0.28, foam_w=0.012, foam_str=0.9, foam_off=-0.004, tex=0.17,
               light_col="#c4e4d6", shadow_col="#0c3644", foam_break=0.36)
    # glow inside the wave's translucent face
    art.add_glow(0.25, 0.66, 0.3, 0.08, "#8ed6c7", 0.16, 1.5)

    # swell 3 (foreground hero swell, curling from lower left)
    xs = np.linspace(0, 1, W)
    y3 = 0.80 - 0.13 * np.exp(-((xs - 0.27) / 0.24) ** 2) + 0.04 * np.sin(xs * math.tau * 1.05 + 2.6) + art.noise1d(69, 4, 3, 0.55) * 0.028 + 0.04 * xs
    fill_below(y3, "#69aaa6", "#092c38", 69, 0.34, foam_w=0.015, foam_str=0.95, foam_off=-0.005, tex=0.2,
               light_col="#d4e9d6", shadow_col="#082a36", foam_break=0.32)
    # secondary foam ripples inside the face
    for k, (off, wd, st) in enumerate([(0.04, 0.007, 0.42), (0.085, 0.005, 0.3)]):
        l = y3 + off + 0.012 * np.sin(xs * math.tau * 2.2 + k * 1.7) + art.noise1d(70 + k, 3, 5, 0.55) * 0.012
        foam_band(art, l, col="#e9f2ea", width=wd, strength=st, seed=75 + k, breakup=0.76, alpha_floor=0.15)

    # sun glints on crests
    art.add_glow(0.20, 0.60, 0.28, 0.06, "#ffd18c", 0.26, 1.5)
    art.add_glow(0.15, 0.78, 0.24, 0.05, "#ffda9c", 0.18, 1.5)

    # sea spray where wave meets cliff
    def draw_spray(d, w, h, layer):
        rng = np.random.default_rng(770)
        for _ in range(240):
            x = rng.normal(0.68, 0.075) * w
            y = rng.normal(0.56, 0.085) * h
            rr = rng.uniform(1.2, 8.0) * rng.random() ** 1.6
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(243, 236, 224, int(rng.uniform(25, 150))))
    art.overlay(draw_spray, blur=1.6)
    art.overlay(draw_spray, blur=7, strength=0.5)

    # main volcanic cliff on the right
    cliff = [(0.665, 0.365), (0.72, 0.31), (0.775, 0.318), (0.835, 0.255), (0.905, 0.225), (0.975, 0.185), (1.06, 0.17),
             (1.06, 1.05), (0.84, 1.05), (0.80, 0.88), (0.735, 0.78), (0.715, 0.66), (0.675, 0.58), (0.66, 0.47)]
    art.paint_poly(cliff, "#3d4f42", "#081412", seed=81, tex=0.24, light_col="#9a7954", shadow_col="#0a1a19", light_x=0.1,
                   rim_col="#ffb571", rim_strength=0.62, rim_px=4, rim_blur=2.2, edge_side="left", noise_base=(10, 8))
    # moss / grass cap on upper right cliff
    moss = [(0.74, 0.308), (0.79, 0.30), (0.84, 0.255), (0.91, 0.228), (0.98, 0.19), (1.05, 0.175), (1.05, 0.30),
            (0.93, 0.335), (0.86, 0.36), (0.78, 0.38), (0.71, 0.39)]
    art.paint_poly(moss, "#486347", "#1a352c", seed=82, tex=0.22, light_col="#c4a468", shadow_col="#19362d", light_x=0.1,
                   rim_col="#ffc17e", rim_strength=0.5, rim_px=3, rim_blur=1.8, edge_side="left")
    # rock strata & cracks
    def draw_cracks(d, w, h, layer):
        rng = np.random.default_rng(812)
        for _ in range(46):
            x = rng.uniform(0.68, 1.02) * w
            y = rng.uniform(0.34, 0.98) * h
            ln_ = rng.uniform(0.04, 0.16) * h
            d.line([(x, y), (x - rng.uniform(4, 28), y + ln_ * 0.55), (x - rng.uniform(0, 34), y + ln_)],
                   fill=(5, 14, 15, int(rng.uniform(60, 140))), width=int(rng.integers(1, 4)))
        # warm lit ridges
        for _ in range(35):
            x = rng.uniform(0.67, 0.86) * w
            y = rng.uniform(0.34, 0.9) * h
            ln_ = rng.uniform(0.02, 0.075) * h
            d.line([(x, y), (x - ln_ * 0.35, y + ln_)], fill=(232, 156, 98, int(rng.uniform(40, 95))), width=int(rng.integers(2, 5)))
    art.overlay(draw_cracks, blur=0.8)

    # crashing foam at cliff base + foam collar
    def draw_splash(d, w, h, layer):
        rng = np.random.default_rng(823)
        # thick bright foam lip surging against cliff
        for k in range(3):
            pts_top, pts_bot = [], []
            for i in range(46):
                t = i / 45
                x = (0.59 + 0.15 * t) * w
                base = (0.665 + 0.16 * t + 0.06 * t * t) * h
                wob = math.sin(t * 9 + k * 1.3) * 9 + rng.uniform(-3, 3)
                th = (16 - 10 * t) * (0.55 + 0.3 * math.sin(t * 5 + k))
                pts_top.append((x, base + wob - th))
                pts_bot.append((x, base + wob + th * 0.55))
            d.polygon(pts_top + pts_bot[::-1], fill=(245, 239, 228, 215 - k * 35))
        for _ in range(70):
            x = rng.uniform(0.6, 0.78) * w
            y = rng.uniform(0.66, 0.86) * h
            rr = rng.uniform(3, 16)
            d.ellipse([x - rr, y - rr * 0.65, x + rr, y + rr * 0.65], fill=(244, 238, 227, int(rng.uniform(45, 150))))
    art.overlay(draw_splash, blur=3.2)
    # spray plume rising up the cliff
    def draw_plume(d, w, h, layer):
        for _ in range(120):
            x = (0.68 + abs(np.random.default_rng(1).normal(0, 0.06))) * w
            y = (0.55 - abs(np.random.default_rng(2).normal(0, 0.10))) * h
            rr = 2 + 10 * np.random.default_rng(3).random()
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(240, 233, 221, 50))
    # (kept subtle, deterministic alternative below)
    # foreground rock bottom-left for framing
    fg_rock = [(-0.04, 0.90), (0.08, 0.865), (0.19, 0.905), (0.275, 0.985), (0.305, 1.06), (-0.04, 1.06)]
    art.paint_poly(fg_rock, "#2c3c36", "#060f0e", seed=91, tex=0.25, light_col="#8e6d4f", shadow_col="#081412", light_x=0.12,
                   rim_col="#e9a56c", rim_strength=0.48, rim_px=4, rim_blur=2.2, edge_side="top")
    # foam curling around foreground rock
    y_fg = wobble_ridge(art, 0.93, 0.022, 1.4, 0.2, 0.012, 3.2, 1.0, seed=93, noise_amp=0.014)
    # apply only left 0.42 region via localized mask: draw foam line then cover right part implicitly by cliff (already painted behind)
    foam_band(art, y_fg, col="#f3ead9", width=0.008, strength=0.62, seed=94, breakup=0.55)

    birds(art, [(0.28, 0.20, 0.55), (0.33, 0.175, 0.46), (0.37, 0.21, 0.38), (0.54, 0.17, 0.42)], col="#f8ecdb", alpha=0.58, scale=0.8)

    return art.save(os.path.join(OUT, "coast-1.webp"), quality=88,
                    preview=os.path.join(RAW, "coast-1.jpg"),
                    grain=0.015, vignette=0.33, bloom=0.26, bloom_thresh=0.72, contrast=1.08,
                    saturation=1.12, temperature=0.008)


# ────────────────────────────────────────────────────────────────
# 04 · 守望者 (coast-2, 4:5) — lighthouse at dusk
# ────────────────────────────────────────────────────────────────
def scene_coast_2():
    W, H = 1200, 1500
    art = Art(W, H, seed=44)
    horizon = 0.585

    # dusk sky
    art.sky([(0.0, "#1b2546"), (0.16, "#334269"), (0.34, "#6f5f83"), (0.48, "#c07c88"),
             (0.56, "#f1a687"), (horizon, "#ffd2a2"), (1, "#ffd2a2")],
            sun=(0.20, 0.565), sun_col="#ffb085", sun_intensity=0.8)
    art.stars(count=120, y_max=0.3, seed=1, col="#f7eede", brightness=0.55)
    art.clouds(4, "#454a70", "#ffb596", sun=(0.2, 0.56), coverage=0.55, softness=0.11, strength=0.78,
               base=(3.0, 2.4), y_fade=(0.02, 0.585), aspect=W / H)
    art.clouds(8, "#5a4e76", "#ffd2ae", sun=(0.2, 0.57), coverage=0.62, softness=0.07, strength=0.55,
               base=(4.8, 3.0), y_fade=(0.2, 0.585), aspect=W / H)
    # crescent moon top right
    mx, my = 0.80, 0.13
    art.add_glow(mx, my, 0.16, 0.15, "#ffe9cf", 0.22, 1.6)
    def draw_moon(d, w, h, layer):
        cx, cy, r = mx * w, my * h, 0.034 * w
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(252, 240, 219, 255))
        # carve crescent with sky-colored disc
        d.ellipse([cx - r + r * 0.52, cy - r * 1.05, cx + r + r * 0.52, cy + r * 0.95], fill=(30, 42, 74, 255))
    art.overlay(draw_moon, blur=0.9)
    draw_sun_disc(art, 0.20, 0.565, 0.032, "#fff0d8", "#ffb48a", 0.72)

    # far headland on the left
    far = art.ridge_line(0.578, 0.02, seed=4, rough=0.5, peaks=[(0.06, 0.045, 0.13), (0.27, 0.02, 0.08)], freq=2.5)
    art.ridge(far, "#3e4567", "#5b607e", seed=4, haze="#e7a291", haze_amt=0.42, texture=0.12, bottom=horizon + 0.02)

    # sea
    art.water(horizon, [(0.0, "#e9aa95"), (0.08, "#687a94"), (0.3, "#2e4a68"), (0.65, "#152f4a"), (1.0, "#0a1c32")],
              seed=61, sun_x=0.20, sun_col="#ffc395", glint=0.72, wave_amp=0.13, streak_base=(3.2, 18), calm=0.2)
    # tiny sailboat on horizon-left
    def draw_boat(d, w, h, layer):
        bx, by = 0.31 * w, 0.612 * h
        d.polygon([(bx - 16, by), (bx + 18, by), (bx + 11, by + 6), (bx - 10, by + 6)], fill=(18, 28, 44, 255))
        d.line([(bx, by - 30), (bx, by)], fill=(18, 28, 44, 255), width=2)
        d.polygon([(bx + 2, by - 29), (bx + 2, by - 5), (bx + 17, by - 5)], fill=(240, 212, 186, 230))
        d.polygon([(bx - 2, by - 24), (bx - 2, by - 6), (bx - 11, by - 6)], fill=(216, 172, 156, 215))
    art.overlay(draw_boat, blur=0.5)

    # main grassy headland
    hill_pts = [(-0.04, 0.80), (0.12, 0.755), (0.28, 0.725), (0.43, 0.705), (0.55, 0.677), (0.65, 0.634),
                (0.735, 0.598), (0.83, 0.585), (0.92, 0.598), (1.04, 0.625), (1.04, 1.06), (-0.04, 1.06)]
    art.paint_poly(hill_pts, "#47604d", "#112a25", seed=41, tex=0.2, light_col="#c3a56d", shadow_col="#17332b", light_x=0.22,
                   rim_col="#ffbd90", rim_strength=0.58, rim_px=4, rim_blur=2.4, edge_side="top", noise_base=(9, 7))
    # darker rolling band inside hill for depth
    band_pts = [(-0.02, 0.84), (0.2, 0.79), (0.42, 0.755), (0.6, 0.72), (0.76, 0.68), (0.9, 0.665), (1.04, 0.675),
                (1.04, 0.82), (0.78, 0.80), (0.5, 0.84), (0.24, 0.89), (-0.02, 0.93)]
    art.paint_poly(band_pts, "#31513f", "#0f2723", seed=42, tex=0.18, light_col="#9b8b62", shadow_col="#102722", light_x=0.22,
                   haze="#27483b", haze_amt=0.1, edge_side="top")

    # lighthouse geometry
    lx = 0.765 * W
    base_y = 0.628 * H
    top_y = 0.302 * H
    lant_y = 0.268 * H
    lantern_cx, lantern_cy = lx, top_y - (top_y - 0.0) * 0 + (top_y - base_y) * 0  # placeholder
    lantern_cy = 0.272 * H

    def half_w_at(y):
        t = (base_y - y) / (base_y - top_y)
        return 52 - 22 * t

    # rotating beams behind tower
    def draw_beams(d, w, h, layer):
        L = (lx, lantern_cy)
        # left long beam — a gentle fan of light, never a white wash
        d.polygon([L, (-0.08 * w, lantern_cy - 0.085 * h), (-0.08 * w, lantern_cy + 0.01 * h)], fill=(255, 230, 175, 42))
        # faint right beam
        d.polygon([L, (1.08 * w, lantern_cy - 0.015 * h), (1.08 * w, lantern_cy + 0.05 * h)], fill=(255, 228, 172, 26))
    art.light_layer(draw_beams, blur=34, strength=0.62, mode="screen")

    # ground shadow cast by tower
    def draw_lh_shadow(d, w, h, layer):
        d.polygon([(lx - 46, base_y + 4), (lx + 48, base_y + 2), (lx + 240, base_y + 72), (lx + 10, base_y + 42)],
                  fill=(6, 20, 18, 130))
    art.overlay(draw_lh_shadow, blur=14)

    # tower, cottage, details
    def draw_lighthouse(d, w, h, layer):
        rng = np.random.default_rng(441)
        cream = (246, 237, 223, 255)
        cream_shadow = (196, 188, 186, 255)
        warm_hi = (255, 234, 202, 255)
        red = (188, 72, 58, 255)
        red_dark = (130, 46, 44, 255)
        slate = (40, 48, 62, 255)
        glow = (255, 209, 118, 255)

        # rock plinth
        d.polygon([(lx - 88, base_y + 8), (lx - 62, base_y - 18), (lx + 56, base_y - 18), (lx + 84, base_y + 8)],
                  fill=(44, 52, 50, 255))
        d.polygon([(lx - 88, base_y + 8), (lx - 62, base_y - 18), (lx - 8, base_y - 18), (lx - 22, base_y + 8)],
                  fill=(66, 72, 66, 255))

        # tower body
        y_bands = [
            (top_y, 30, 30, cream),  # gallery base
            (top_y + 26, 35, 35, red),  # top red band
            (top_y + 82, 39, 39, cream),
            (base_y - 112, 46, 46, red),  # lower red band
            (base_y - 56, 50, 50, cream),
            (base_y, 52, 52, cream),
        ]
        # full body silhouette first
        body = [(lx - half_w_at(base_y), base_y), (lx + half_w_at(base_y), base_y),
                (lx + half_w_at(top_y), top_y), (lx - half_w_at(top_y), top_y)]
        d.polygon(body, fill=cream)
        # red bands clipped manually to trapezoid
        for (ya, yb) in [(top_y + 24, top_y + 78), (base_y - 152, base_y - 96)]:
            wa, wb = half_w_at(ya), half_w_at(yb)
            d.polygon([(lx - wa, ya), (lx + wa, ya), (lx + wb, yb), (lx - wb, yb)], fill=red)
            # shadow red side
            d.polygon([(lx + wa * 0.28, ya), (lx + wa, ya), (lx + wb, yb), (lx + wb * 0.28, yb)], fill=red_dark)
        # cylindrical shading: right side cool shadow, left side warm rim
        d.polygon([(lx + 10, top_y), (lx + half_w_at(top_y), top_y), (lx + half_w_at(base_y), base_y), (lx + 16, base_y)],
                  fill=(35, 42, 66, 56))
        d.polygon([(lx + 26, top_y), (lx + half_w_at(top_y) - 1, top_y), (lx + half_w_at(base_y) - 1, base_y), (lx + 34, base_y)],
                  fill=(26, 32, 58, 58))
        d.polygon([(lx - half_w_at(top_y), top_y), (lx - half_w_at(top_y) + 7, top_y), (lx - half_w_at(base_y) + 8, base_y), (lx - half_w_at(base_y), base_y)],
                  fill=(255, 240, 218, 235))
        # base trim
        d.rectangle([lx - 58, base_y - 10, lx + 58, base_y], fill=slate)
        d.rectangle([lx - 58, base_y - 10, lx - 12, base_y], fill=(66, 76, 86, 255))

        # windows & door along tower
        def window(wy, ww, wh, lit=False, arch=True):
            ww_ = ww
            if arch:
                d.pieslice([lx - ww_ / 2 - 3, wy - ww_ / 2 - 3, lx + ww_ / 2 + 3, wy + ww_ / 2 + 3], start=180, end=360, fill=(52, 58, 70, 255))
                d.rectangle([lx - ww_ / 2 - 3, wy, lx + ww_ / 2 + 3, wy + wh + 3], fill=(52, 58, 70, 255))
            d.rectangle([lx - ww_ / 2, wy, lx + ww_ / 2, wy + wh], fill=glow if lit else (28, 40, 58, 255))
            if arch:
                d.pieslice([lx - ww_ / 2, wy - ww_ / 2, lx + ww_ / 2, wy + ww_ / 2], start=180, end=360, fill=glow if lit else (28, 40, 58, 255))
            d.line([(lx, wy - ww_ / 2), (lx, wy + wh)], fill=(220, 206, 186, 255), width=3)
            d.line([(lx - ww_ / 2, wy + wh * 0.48), (lx + ww_ / 2, wy + wh * 0.48)], fill=(220, 206, 186, 255), width=3)
        window(top_y + 128, 18, 34, lit=True)
        window(top_y + 236, 19, 36, lit=False)
        window(top_y + 344, 21, 38, lit=True)
        # door at base
        d.rounded_rectangle([lx - 19, base_y - 70, lx + 19, base_y - 8], radius=18, fill=(48, 58, 66, 255))
        d.rounded_rectangle([lx - 14, base_y - 64, lx + 14, base_y - 8], radius=13, fill=(28, 38, 46, 255))
        d.ellipse([lx + 6, base_y - 38, lx + 11, base_y - 33], fill=(236, 194, 112, 255))

        # gallery / balcony
        d.rectangle([lx - 40, top_y - 8, lx + 40, top_y + 2], fill=slate)
        d.rectangle([lx - 40, top_y - 8, lx - 6, top_y + 2], fill=(86, 94, 102, 255))
        # railing
        for rx in np.linspace(lx - 38, lx + 38, 9):
            d.line([(rx, top_y - 30), (rx, top_y - 8)], fill=slate, width=3)
        d.line([(lx - 40, top_y - 30), (lx + 40, top_y - 30)], fill=slate, width=4)
        d.line([(lx - 40, top_y - 20), (lx + 40, top_y - 20)], fill=slate, width=2)
        # lantern room
        d.rectangle([lx - 26, lant_y - 6, lx + 26, top_y - 30], fill=(255, 214, 128, 255))
        # mullions
        for rx in (lx - 26, lx - 9, lx + 9, lx + 26):
            d.line([(rx, lant_y - 8), (rx, top_y - 30)], fill=slate, width=4)
        d.line([(lx - 26, lant_y + 28), (lx + 26, lant_y + 28)], fill=slate, width=3)
        # brightest core
        d.ellipse([lx - 12, lant_y + 14, lx + 12, lant_y + 50], fill=(255, 247, 218, 255))
        # dome cap
        d.pieslice([lx - 31, lant_y - 56, lx + 31, lant_y + 8], start=180, end=360, fill=red)
        d.pieslice([lx - 31, lant_y - 56, lx + 31, lant_y + 8], start=270, end=360, fill=red_dark)
        d.rectangle([lx - 33, lant_y - 8, lx + 33, lant_y + 2], fill=slate)
        d.rectangle([lx - 5, lant_y - 70, lx + 5, lant_y - 48], fill=slate)
        d.ellipse([lx - 8, lant_y - 80, lx + 8, lant_y - 64], fill=red)
        d.line([(lx, lant_y - 80), (lx, lant_y - 102)], fill=slate, width=3)

        # keeper's cottage to the left of tower base
        ct_x, ct_base = lx - 100, base_y + 4
        cw, ch = 118, 60
        d.rectangle([ct_x - cw / 2, ct_base - ch, ct_x + cw / 2, ct_base], fill=(238, 226, 208, 255))
        d.rectangle([ct_x + 8, ct_base - ch, ct_x + cw / 2, ct_base], fill=(196, 184, 174, 255))
        d.polygon([(ct_x - cw / 2 - 12, ct_base - ch + 4), (ct_x - 8, ct_base - ch - 42), (ct_x + cw / 2 + 12, ct_base - ch + 4)], fill=red)
        d.polygon([(ct_x - 8, ct_base - ch - 42), (ct_x + cw / 2 + 12, ct_base - ch + 4), (ct_x + 22, ct_base - ch + 4)], fill=red_dark)
        d.rectangle([ct_x - 30, ct_base - ch + 20, ct_x - 8, ct_base - ch + 44], fill=glow)
        d.line([(ct_x - 19, ct_base - ch + 20), (ct_x - 19, ct_base - ch + 44)], fill=(232, 222, 200, 255), width=2)
        d.line([(ct_x - 30, ct_base - ch + 32), (ct_x - 8, ct_base - ch + 32)], fill=(232, 222, 200, 255), width=2)
        d.rectangle([ct_x + 14, ct_base - 42, ct_x + 36, ct_base], fill=(44, 54, 62, 255))
        d.rectangle([ct_x + 46, ct_base - ch + 18, ct_x + 62, ct_base - ch + 40], fill=(28, 44, 64, 255))
        # chimney
        d.rectangle([ct_x - 28, ct_base - ch - 66, ct_x - 12, ct_base - ch - 32], fill=(158, 76, 64, 255))
        d.rectangle([ct_x - 31, ct_base - ch - 68, ct_x - 9, ct_base - ch - 61], fill=slate)
        # drifting chimney smoke
        for i, (ox, oy, rr, aa) in enumerate([(-20, -84, 15, 60), (-34, -104, 22, 45), (-24, -128, 28, 32), (-44, -154, 34, 22)]):
            d.ellipse([ct_x + ox - rr, ct_base - ch + oy - rr, ct_x + ox + rr, ct_base - ch + oy + rr], fill=(228, 214, 210, aa))

    art.overlay(draw_lighthouse, blur=0.55)

    # lantern glow & soft window glow
    art.add_glow(lx / W, lantern_cy / H, 0.14, 0.13, "#ffe2a4", 0.5, 1.7)
    art.add_glow(lx / W, 0.33, 0.05, 0.055, "#ffe6ae", 0.55, 2.0)
    art.add_glow((lx - 100 - 19) / W, (base_y - 38) / H, 0.045, 0.04, "#ffcf88", 0.34, 1.8)
    # thin lens-flare streak across lantern
    def draw_flare(d, w, h, layer):
        d.line([(lx - 150, lantern_cy), (lx + 150, lantern_cy)], fill=(255, 236, 190, 110), width=3)
        d.line([(lx, lantern_cy - 60), (lx, lantern_cy + 60)], fill=(255, 236, 190, 60), width=2)
    art.light_layer(draw_flare, blur=6, strength=0.75, mode="screen")

    # grass tufts on hill
    rng = np.random.default_rng(445)
    def draw_hill_tufts(d, w, h, layer):
        for _ in range(360):
            x = rng.uniform(0, 1)
            # rough hill surface estimate
            top = 0.80 - 0.28 * x + 0.05 * math.sin(x * 7.0)
            y = rng.uniform(max(0.6, top + 0.04), min(0.99, top + 0.34))
            length = rng.uniform(0.012, 0.04) * h * (0.6 + 0.7 * y)
            col = C("#b59864") if rng.random() < 0.3 else C(rng.choice(["#24483a", "#1b3a30", "#365845"]))
            cc = tuple(int(v * 255) for v in col) + (int(rng.uniform(60, 150)),)
            d.line([(x * w, y * h), (x * w + rng.uniform(-0.012, 0.012) * w, y * h - length)], fill=cc, width=int(rng.integers(2, 5)))
    art.overlay(draw_hill_tufts, blur=0.7)

    # foreground wildflowers & tall grass
    grass_and_flowers(art, 0.82, 1.0, seed=47, count=70, grass_count=440, flower_scale=0.95)

    # porch light & warm reflection tint on rim
    art.add_glow(0.22, 0.60, 0.34, 0.06, "#ffb58c", 0.2, 1.5)
    birds(art, [(0.48, 0.22, 0.62), (0.53, 0.19, 0.5), (0.58, 0.225, 0.4), (0.31, 0.30, 0.42)], col="#f5e3d1", alpha=0.55, scale=0.85)
    # soft haze low on horizon
    art.fog_band(cy=0.605, height=0.024, col="#eaa991", strength=0.22, seed=48)

    return art.save(os.path.join(OUT, "coast-2.webp"), quality=88,
                    preview=os.path.join(RAW, "coast-2.jpg"),
                    grain=0.015, vignette=0.32, bloom=0.28, bloom_thresh=0.72, contrast=1.06,
                    saturation=1.08, temperature=0.006)


# ────────────────────────────────────────────────────────────────
# 05 · 蓝色港湾 (coast-3, 3:2) — Nordic harbour at blue hour
# ────────────────────────────────────────────────────────────────
def scene_coast_3():
    W, H = 1500, 1000
    art = Art(W, H, seed=55)
    horizon = 0.60
    water_line = 0.665

    art.sky([(0.0, "#0c1634"), (0.2, "#1a2852"), (0.4, "#35457a"), (0.52, "#6e6190"),
             (0.58, "#b9809a"), (horizon, "#e7a394"), (1, "#e7a394")],
            sun=(0.42, horizon - 0.005), sun_col="#e9a395", sun_intensity=0.55)
    art.stars(count=220, y_max=0.36, seed=3, col="#f5efe4", brightness=0.62)
    # faint pink cloud bands
    art.clouds(4, "#353f6c", "#d39aa2", sun=(0.42, 0.58), coverage=0.58, softness=0.12, strength=0.55,
               base=(3.0, 2.6), y_fade=(0.08, 0.59), aspect=W / H)
    # moon crescent
    mx, my = 0.155, 0.155
    art.add_glow(mx, my, 0.15, 0.15, "#ffe9d2", 0.24, 1.6)
    def draw_moon(d, w, h, layer):
        cx, cy, r = mx * w, my * h, 0.030 * w
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(253, 243, 224, 255))
        d.ellipse([cx - r + r * 0.55, cy - r * 1.06, cx + r + r * 0.55, cy + r * 0.94], fill=(22, 35, 76, 255))
    art.overlay(draw_moon, blur=0.8)

    # mountains behind
    m1 = art.ridge_line(0.555, 0.045, seed=4, rough=0.53, peaks=[(0.16, 0.085, 0.14), (0.62, 0.12, 0.19), (0.93, 0.065, 0.1)], freq=2.6)
    art.ridge(m1, "#343e6c", "#4a4f7c", seed=4, light_col="#7a6d96", shadow_col="#2c3764", light_x=0.4,
              haze="#b9869e", haze_amt=0.32, texture=0.12, bottom=horizon + 0.01)
    m2 = art.ridge_line(0.588, 0.032, seed=5, rough=0.55, peaks=[(0.08, 0.045, 0.15), (0.48, 0.038, 0.1), (0.84, 0.05, 0.17)], freq=3.2)
    art.ridge(m2, "#1d2b54", "#16244a", seed=5, light_col="#544c7c", shadow_col="#111d41", light_x=0.4,
              haze="#8f7a9d", haze_amt=0.12, texture=0.16, bottom=horizon + 0.01)
    # snow strip on far mountains
    snow = art.ridge_line(0.548, 0.04, seed=8, rough=0.53, peaks=[(0.16, 0.075, 0.12), (0.62, 0.11, 0.16), (0.93, 0.055, 0.09)], freq=2.6)
    # low mist at mountain feet
    art.fog_band(cy=0.595, height=0.03, col="#8b7e9f", strength=0.3, seed=6)

    # water
    art.water(horizon, [(0.0, "#c98f97"), (0.07, "#636b98"), (0.24, "#253568"), (0.58, "#12214c"), (1.0, "#071330")],
              seed=61, sun_x=0.42, sun_col="#e9a3a0", glint=0.45, wave_amp=0.11, streak_base=(3.3, 24), calm=0.35)

    # subtle warm/cool horizon haze
    art.add_glow(0.46, horizon, 0.36, 0.055, "#e6a09c", 0.2, 1.4)

    # helper for cabins with reflections
    rng = np.random.default_rng(551)
    # define cabins: (cx_norm, base_y_norm, width_px, height_px, wall, roof, cols, stilts_px)
    cabins = [
        (0.115, water_line - 0.018, 138, 66, "#3d5578", "#1c2636", 2, 34),
        (0.225, water_line - 0.032, 168, 112, "#d39448", "#7d3a2c", 2, 48),
        (0.322, water_line - 0.016, 122, 82, "#e4d7c0", "#2b3644", 2, 40),
        (0.425, water_line - 0.034, 176, 102, "#b34a3e", "#242e3c", 3, 52),
        (0.542, water_line - 0.017, 120, 76, "#386b70", "#1f2936", 2, 42),
        (0.642, water_line - 0.036, 188, 132, "#d99c4d", "#7a382b", 3, 58),
        (0.748, water_line - 0.016, 120, 82, "#e8dbc5", "#283241", 2, 42),
        (0.838, water_line - 0.030, 160, 108, "#b84a3f", "#222c3a", 2, 50),
        (0.933, water_line - 0.017, 124, 78, "#3b5f84", "#1b2535", 2, 40),
    ]

    # reflections first (blurred and broken by ripples)
    def draw_reflections(d, w, h, layer):
        rng2 = np.random.default_rng(552)
        wl = water_line * h
        for (cx, by, wd, ht, wall, roof, cols, stilts) in cabins:
            x0, x1 = (cx * w - wd / 2), (cx * w + wd / 2)
            top = by * h
            wc = C(wall)
            # body reflection
            rp = [
                (x0, wl + 6), (x1, wl + 6),
                (x1 - wd * 0.04, wl + ht * 1.15), (x0 + wd * 0.04, wl + ht * 1.15)
            ]
            d.polygon(rp, fill=tuple(int(v * 255) for v in wc) + (92,))
            # roof reflection
            d.polygon([(x0 - wd * 0.06, wl + 4), (cx * w, wl + ht * 0.2), (x1 + wd * 0.06, wl + 4)],
                      fill=tuple(int(v * 255) for v in C(roof)) + (110,))
            # warm window streaks
            for k in range(cols + 1):
                wx = x0 + wd * (0.25 + 0.5 * (k / max(1, cols))) + rng2.uniform(-wd * 0.06, wd * 0.06)
                rr = rng2.uniform(wd * 0.05, wd * 0.11)
                top_y = wl + rng2.uniform(14, ht * 0.35)
                bot_y = top_y + rng2.uniform(ht * 0.5, ht * 1.25)
                d.rounded_rectangle([wx - rr, top_y, wx + rr, bot_y], radius=int(rr), fill=(255, 200, 112, 110))
        # small dark boat silhouettes reflected
        for bx in (0.50, 0.71, 0.90):
            d.ellipse([bx * w - 40, wl + 34, bx * w + 40, wl + 52], fill=(8, 16, 36, 130))

    art.overlay(draw_reflections, blur=11, mode="over", strength=1.0)
    # window light pools in reflection (additive glow below waterline)
    dots = []
    for (cx, by, wd, ht, wall, roof, cols, stilts) in cabins:
        for k in range(cols):
            wx = cx + (k - (cols - 1) / 2) * (wd / max(2, cols + 1)) / W * 1.25
            dots.append((wx, water_line + ht / H * 0.45, 0.032 + ht / H * 0.24, "#ffbf6b", 0.42))
    glow_dots(art, dots, blur_frac=0.016, strength=0.75)
    # dark dock / boardwalk silhouette at waterline
    def draw_waterfront(d, w, h, layer):
        wl = water_line * h
        d.rectangle([0, wl - 4, w, wl + 6], fill=(16, 26, 48, 200))
        for x in np.linspace(0, w, 60):
            d.rectangle([x, wl - 2, x + 5, wl + 12], fill=(11, 20, 38, 210))
        # stilts for each cabin
        for (cx, by, wd, ht, wall, roof, cols, stilts) in cabins:
            x0, x1 = cx * w - wd * 0.36, cx * w + wd * 0.36
            base = by * h
            for sx in np.linspace(x0, x1, 5):
                d.line([(sx, base - 4), (sx, wl + 16)], fill=(12, 20, 36, 235), width=5)
            d.line([(x0 - 10, base - 2), (x1 + 10, base - 2)], fill=(24, 34, 52, 240), width=6)
    art.overlay(draw_waterfront, blur=0.5)

    # cabins
    def draw_cabins(d, w, h, layer):
        for i, (cx, by, wd, ht, wall, roof, cols, stilts) in enumerate(cabins):
            gable_house(d, cx * w, by * h, wd, ht, wall, roof, trim="#f3e9d6", lit_ratio=0.86, rng=rng, windows=cols,
                        door=(cols >= 3), roof_h=ht * (0.62 if i % 2 == 0 else 0.72))
    art.overlay(draw_cabins, blur=0.5)

    # extra lights: dock lanterns, window glows, boat lanterns
    ldots = []
    for (cx, by, wd, ht, wall, roof, cols, stilts) in cabins:
        # gentle local glow for lit windows
        art.add_glow(cx, (by - 0.035), wd / W * 0.7, ht / H * 0.9, "#ffbd6e", 0.12, 1.8)
        ldots.append((cx, by - ht / H * 0.42, 0.010 + wd / W * 0.05, "#ffd586", 0.75))
    # reflection glints directly on water for each cabin
    for (cx, by, wd, ht, wall, roof, cols, stilts) in cabins:
        ldots.append((cx, water_line + 0.035, 0.035 + wd / W * 0.16, "#ffbb66", 0.52))
    glow_dots(art, ldots, blur_frac=0.009, strength=1.0)
    # a few warm cooler pinpoints
    extra_dots = [(x, y, 0.0038, "#ffe1a4", 1.0) for x, y in
                  [(0.064, 0.613), (0.388, 0.606), (0.492, 0.615), (0.60, 0.602), (0.696, 0.612), (0.794, 0.604), (0.888, 0.617), (0.975, 0.606)]]
    glow_dots(art, extra_dots, blur_frac=0.005, strength=1.15)

    # small rowboats & buoy in foreground water
    def draw_boats(d, w, h, layer):
        wl = water_line * h
        # foreground left rowboat
        bx, by = 0.155 * w, 0.885 * h
        d.polygon([(bx - 92, by - 8), (bx + 98, by - 14), (bx + 70, by + 26), (bx - 66, by + 28)], fill=(11, 22, 33, 255))
        d.polygon([(bx - 84, by - 6), (bx + 40, by - 10), (bx + 22, by + 4), (bx - 70, by + 6)], fill=(24, 40, 52, 255))
        d.arc([bx - 94, by - 20, bx + 100, by + 24], start=182, end=356, fill=(86, 92, 110, 190), width=5)
        # lantern at bow
        d.line([(bx + 96, by - 12), (bx + 100, by - 72)], fill=(12, 20, 30, 255), width=4)
        d.ellipse([bx + 86, by - 92, bx + 114, by - 64], fill=(255, 202, 108, 255))
        d.polygon([(bx + 104, by - 4), (bx + 92, by - 64), (bx + 150, by - 6)], fill=(255, 190, 100, 36))
        # second small boat mid water
        bx2, by2 = 0.735 * w, 0.758 * h
        d.polygon([(bx2 - 46, by2 - 5), (bx2 + 48, by2 - 8), (bx2 + 36, by2 + 11), (bx2 - 34, by2 + 12)], fill=(10, 20, 34, 255))
        d.line([(bx2 + 2, by2 - 6), (bx2 + 2, by2 - 40)], fill=(12, 22, 34, 255), width=3)
        d.ellipse([bx2 - 4, by2 - 46, bx2 + 8, by2 - 34], fill=(255, 206, 114, 255))
    art.overlay(draw_boats, blur=0.7)
    # boat lantern glows + reflection
    art.add_glow(0.155 + 100 / W, 0.885 - 78 / H, 0.085, 0.075, "#ffc070", 0.42, 1.6)
    art.add_glow(0.155, 0.946, 0.05, 0.022, "#ffbe6a", 0.45, 1.5)
    art.add_glow(0.736, 0.766, 0.032, 0.032, "#ffc070", 0.4, 1.6)
    # low mist over distant water
    art.fog_band(cy=0.635, height=0.022, col="#7c7ba6", strength=0.2, seed=62)

    # distant masts with tiny lights on the right
    def draw_masts(d, w, h, layer):
        for x, ht in [(0.975, 0.13), (0.952, 0.10), (0.992, 0.085)]:
            d.line([(x * w, 0.64 * h), (x * w, (0.64 - ht) * h)], fill=(16, 24, 46, 230), width=2)
            d.line([(x * w - 14, (0.64 - ht * 0.72) * h), (x * w, (0.64 - ht * 0.85) * h), (x * w + 14, (0.64 - ht * 0.72) * h)], fill=(16, 24, 46, 200), width=2)
            d.ellipse([x * w - 3, (0.64 - ht) * h - 3, x * w + 3, (0.64 - ht) * h + 3], fill=(255, 218, 150, 255))
    art.overlay(draw_masts, blur=0.6)
    glow_dots(art, [(0.975, 0.51, 0.007, "#ffd18a", 0.8), (0.952, 0.54, 0.006, "#ffd18a", 0.65), (0.992, 0.555, 0.006, "#ffd18a", 0.6)], blur_frac=0.005, strength=1.0)

    # subtle textural grain on sky/water & reflection ripples
    rng3 = np.random.default_rng(559)
    def draw_ripples(d, w, h, layer):
        wl = water_line * h
        for _ in range(70):
            y = rng3.uniform(0.675, 0.985) * h
            depth = (y - wl) / (h - wl)
            x = rng3.uniform(0.0, 0.86) * w
            ln_ = rng3.uniform(30, 190) * (0.4 + depth)
            col = (208, 160, 165, int(rng3.uniform(18, 48))) if rng3.random() < 0.35 else (14, 28, 58, int(rng3.uniform(30, 70)))
            d.line([(x, y), (x + ln_, y + rng3.uniform(-2, 2))], fill=col, width=int(rng3.integers(1, 4)))
    art.overlay(draw_ripples, blur=2.0)

    return art.save(os.path.join(OUT, "coast-3.webp"), quality=88,
                    preview=os.path.join(RAW, "coast-3.jpg"),
                    grain=0.014, vignette=0.36, bloom=0.32, bloom_thresh=0.66, contrast=1.07,
                    saturation=1.1, temperature=-0.004, lift=(0.008, 0.009, 0.016))


# ────────────────────────────────────────────────────────────────
# 06 · 潮汐的纹理 (coast-4, 4:3) — aerial black-sand beach abstract
# ────────────────────────────────────────────────────────────────
def scene_coast_4():
    W, H = 1440, 1080
    art = Art(W, H, seed=66)
    xs = np.linspace(0, 1, W)

    n_a = art.noise1d(601, 4, 3, 0.55)
    n_b = art.noise1d(602, 4, 4, 0.58)
    c1 = 0.145 + 0.070 * np.sin(xs * math.tau * 0.88 + 0.5) + 0.026 * np.sin(xs * math.tau * 2.15 + 1.1) + n_a * 0.022
    c2 = 0.345 + 0.080 * np.sin(xs * math.tau * 0.78 + 2.3) + 0.025 * np.sin(xs * math.tau * 2.55 + 0.2) + n_b * 0.022
    c3 = 0.555 + 0.072 * np.sin(xs * math.tau * 0.72 + 4.1) + 0.028 * np.sin(xs * math.tau * 2.3 + 2.0) + n_a * 0.02 + 0.045 * xs
    c4 = 0.785 + 0.058 * np.sin(xs * math.tau * 0.86 + 0.9) + 0.022 * np.sin(xs * math.tau * 2.4 + 0.5) + n_b * 0.018 - 0.045 * xs
    curves = [c1, c2, c3, c4]

    # base: wet black sand with sunset mirror sheen
    art.grad([(0.0, "#3a4d4e"), (0.3, "#1d2e31"), (0.68, "#0f191d"), (1.0, "#070c0f")])
    # warm sky reflection top-right, teal top-left
    art.add_glow(0.82, 0.04, 0.55, 0.33, "#e3a06c", 0.42, 1.4)
    art.add_glow(0.12, 0.06, 0.42, 0.28, "#4d8a8d", 0.3, 1.4)
    art.add_glow(0.48, 0.52, 0.5, 0.12, "#d39768", 0.14, 1.6)
    # sand mottling and streaks
    n_sand = art.noise(611, 5, (5, 9), 0.58)
    n_fine = art.noise(612, 4, (24, 42), 0.62)
    art.img = art.img * (0.8 + 0.38 * n_sand[..., None]) + ((n_fine - 0.5) * 0.05)[..., None]
    # glossy horizontal streaks in wet sand
    gl = (art.X * 0.7 + art.Y * 0.5)
    n_gl = art.noise(613, 4, (2, 34), 0.6)
    art.img = art.img + ((n_gl - 0.45) * 0.16 * (1.0 - art.Y * 0.35))[..., None] * C("#f2b581")[None, None, :]

    # top sea band (above c1): glassy turquoise water reflecting sunset
    top_mask = 1.0 - smoothstep(-0.003, 0.003, art.Y - c1[None, :])
    sea_depth = np.clip(art.Y / np.maximum(0.05, c1[None, :]), 0.0, 1.0)
    sea_col = C("#3f878a")[None, None, :] * (1.0 - sea_depth[..., None]) + C("#174854")[None, None, :] * sea_depth[..., None]
    sea_col = sea_col + (np.exp(-((art.X - 0.80) / 0.34) ** 2) * (1.0 - sea_depth * 0.55) * 0.95)[..., None] * C("#f4b37d")[None, None, :]
    sea_col = sea_col + (np.exp(-((art.X - 0.10) / 0.28) ** 2) * (1.0 - sea_depth * 0.4) * 0.35)[..., None] * C("#c0e2d4")[None, None, :]
    sea_col = sea_col * (0.82 + 0.36 * n_sand[..., None])
    # ripple highlights in top sea
    rip = art.noise(614, 4, (3, 26), 0.6)
    sea_col = sea_col + (smoothstep(0.55, 0.85, rip) * 0.22)[..., None] * C("#ffe2b8")[None, None, :]
    art.img = art.img * (1.0 - top_mask[..., None]) + sea_col * top_mask[..., None]

    # band between c2 and c3: glassy swash sheet of shallow water over sand
    m23 = smoothstep(-0.004, 0.004, art.Y - c2[None, :]) * (1.0 - smoothstep(-0.004, 0.004, art.Y - c3[None, :]))
    d23 = np.clip((art.Y - c2[None, :]) / np.maximum(0.05, (c3 - c2)[None, :]), 0.0, 1.0)
    swash = C("#2e6c72")[None, None, :] * (1.0 - d23[..., None] * 0.45) + C("#0e313b")[None, None, :] * (d23[..., None] * 0.45)
    swash = swash + (np.exp(-((art.X - 0.75) / 0.32) ** 2) * 0.55)[..., None] * C("#e6a274")[None, None, :]
    swash = swash * (0.82 + 0.36 * art.noise(621, 4, (4, 20), 0.6)[..., None])
    rips = smoothstep(0.56, 0.84, art.noise(622, 4, (3, 28), 0.6))
    swash = swash + (rips * 0.26)[..., None] * C("#d4ebe2")[None, None, :]
    art.img = art.img * (1.0 - m23[..., None] * 0.84) + swash * m23[..., None] * 0.84

    # band between c1 and c2: wet sand mirror with soft sky gradient
    m12 = smoothstep(-0.004, 0.004, art.Y - c1[None, :]) * (1.0 - smoothstep(-0.004, 0.004, art.Y - c2[None, :]))
    d12 = np.clip((art.Y - c1[None, :]) / np.maximum(0.05, (c2 - c1)[None, :]), 0.0, 1.0)
    film = C("#243c40")[None, None, :] * (1.0 - d12[..., None] * 0.55) + C("#0d1a1f")[None, None, :] * (d12[..., None] * 0.55)
    film = film + (np.exp(-((art.X - 0.78) / 0.3) ** 2) * 0.8 * (1.0 - d12 * 0.5))[..., None] * C("#e2a171")[None, None, :]
    film = film + (np.exp(-((art.X - 0.16) / 0.25) ** 2) * 0.3)[..., None] * C("#5c9297")[None, None, :]
    film = film * (0.86 + 0.26 * n_sand[..., None])
    # fine mirror streak highlights
    film = film + (smoothstep(0.6, 0.9, art.noise(623, 4, (2, 30), 0.6)) * 0.2)[..., None] * C("#ffd3a2")[None, None, :]
    art.img = art.img * (1.0 - m12[..., None] * 0.72) + film * m12[..., None] * 0.72

    # foam ribbons & lace
    def foam_ribbon(curve, seed, width=0.016, strength=0.92, offset=0.0, trail=True, col="#f7efe1"):
        dy = art.Y - (curve[None, :] + offset)
        n1 = art.noise(seed, 5, (5, 26), 0.6)
        n2 = art.noise(seed + 1, 4, (13, 44), 0.62)
        w = width * (0.45 + 1.0 * n1)
        core = np.exp(-(dy / np.maximum(1e-4, w)) ** 2)
        # ragged edge: stronger toward one side using n2
        edge = smoothstep(-0.01, 0.015, dy + (n2 - 0.5) * 0.035)
        brk = 0.35 + 0.65 * smoothstep(0.25, 0.72, n1 * 0.6 + n2 * 0.4)
        a = np.clip(core * (0.55 + 0.45 * edge) * brk * strength, 0.0, 1.0)
        art.over(col, a)
        # teal glow just on the water side
        art.add(np.clip(np.exp(-((dy + 0.02) / 0.04) ** 2) * 0.08, 0, 1)[..., None] * C("#bfe6df")[None, None, :], 1.0)

        if trail:
            # lacy secondary foam following the main ribbon
            for k, (off, wd, st) in enumerate([(0.032, 0.007, 0.42), (0.065, 0.0045, 0.28)]):
                c_off = 0.012 * np.sin(xs * math.tau * (2.2 + k * 0.8) + seed * 0.7 + k) + (art.noise1d(seed + 10 + k, 4, 5, 0.55) * 0.018)
                dy2 = art.Y - (curve[None, :] + off + c_off[None, :])
                lace_n = art.noise(seed + 20 + k, 4, (10, 36), 0.62)
                lace = np.exp(-(dy2 / (wd * (0.5 + 0.9 * n2))) ** 2) * smoothstep(0.42, 0.75, lace_n)
                art.over(col, np.clip(lace * st, 0.0, 1.0))

    # wispy streaks inside top sea
    for k, (yy, wd, st) in enumerate([(0.055, 0.005, 0.32), (0.095, 0.004, 0.24)]):
        yl = yy + 0.03 * np.sin(xs * math.tau * 0.9 + k * 1.7) + 0.014 * np.sin(xs * math.tau * 2.8 + k) + art.noise1d(640 + k, 3, 4, 0.55) * 0.016
        foam_band(art, yl, col="#eaf4ee", width=wd, strength=st, seed=645 + k, breakup=0.68)

    foam_ribbon(c1, 651, width=0.017, strength=0.9, offset=-0.002, trail=True)
    foam_ribbon(c2, 661, width=0.014, strength=0.62, offset=0.002, trail=False)
    foam_ribbon(c3, 671, width=0.021, strength=0.95, offset=-0.004, trail=True)
    foam_ribbon(c4, 681, width=0.016, strength=0.8, offset=-0.002, trail=True)

    # foreground lower-right: extra thin curling foam lace over dark sand
    yl = 0.93 + 0.025 * np.sin(xs * math.tau * 1.3 + 0.6) + art.noise1d(690, 3, 4, 0.55) * 0.014
    foam_band(art, yl, col="#f1e8d9", width=0.007, strength=0.38, seed=691, breakup=0.74)

    # wet sand golden sheen pools between waves
    art.add_glow(0.72, 0.47, 0.30, 0.035, "#ffcf92", 0.36, 1.5)
    art.add_glow(0.22, 0.72, 0.25, 0.04, "#f7bd8c", 0.26, 1.5)
    art.add_glow(0.52, 0.96, 0.32, 0.035, "#ffc084", 0.2, 1.5)

    # dark volcanic rocks poking through in foreground and mid water, with foam collars
    rocks = [
        (0.145, 0.865, 64, 34, 611), (0.205, 0.902, 32, 20, 612), (0.875, 0.44, 46, 28, 613), (0.92, 0.468, 24, 15, 614),
    ]
    for i, (rx, ry, rw, rh, sd) in enumerate(rocks):
        # foam collar
        def draw_collar(d, w, h, layer, rx=rx, ry=ry, rw=rw, rh=rh):
            cx, cy = rx * w, ry * h
            for rr, aa in [(rw * 1.85, 40), (rw * 1.45, 80), (rw * 1.18, 170)]:
                d.ellipse([cx - rr, cy - rh * (rr / rw * 1.15), cx + rr, cy + rh * (rr / rw * 1.15)], fill=(244, 236, 223, aa))
        art.overlay(draw_collar, blur=6)
        # rock shape via mask noise polygon
        rng_r = np.random.default_rng(sd)
        pts = []
        k = 14
        for j in range(k):
            ang = j / k * math.tau
            rad = 1.0 + rng_r.uniform(-0.22, 0.22)
            pts.append((rx + math.cos(ang) * rw / W * rad, ry + math.sin(ang) * rh / H * rad))
        art.paint_poly(pts, "#2c3335", "#0a1012", seed=sd, tex=0.26, light_col="#a37558", shadow_col="#0b1316", light_x=0.8,
                       rim_col="#f3c293", rim_strength=0.45, rim_px=3, rim_blur=1.6, edge_side="top")
        # foam breaking over rock
        def draw_over_foam(d, w, h, layer, rx=rx, ry=ry, rw=rw, rh=rh):
            cx, cy = rx * w, ry * h
            d.arc([cx - rw * 1.05, cy - rh * 0.9, cx + rw * 0.6, cy + rh * 0.9], start=190, end=330, fill=(247, 240, 228, 175), width=7)
        art.overlay(draw_over_foam, blur=2.2)

    # a tiny solitary figure walking on wet sand for scale? keep abstract but add two subtle footprints trail instead
    rng_fp = np.random.default_rng(699)
    def draw_footprints(d, w, h, layer):
        for k in range(12):
            t = k / 11
            x = (0.46 + 0.06 * t + 0.025 * math.sin(t * 3.2)) * w
            y = (0.72 + 0.2 * t) * h
            side = -1 if k % 2 == 0 else 1
            rx_, ry_ = 5 + 4 * t, 9 + 6 * t
            px_ = x + side * rx_ * 1.3
            d.ellipse([px_ - rx_, y - ry_, px_ + rx_, y + ry_], fill=(4, 10, 12, 130))
    art.overlay(draw_footprints, blur=2.0)

    return art.save(os.path.join(OUT, "coast-4.webp"), quality=88,
                    preview=os.path.join(RAW, "coast-4.jpg"),
                    grain=0.014, vignette=0.3, bloom=0.24, bloom_thresh=0.72, contrast=1.08,
                    saturation=1.1, temperature=0.008)


# ────────────────────────────────────────────────────────────────
# 07 · 湖心清晨 (wild-1, 3:2) — misty alpine lake at sunrise with cabin
# ────────────────────────────────────────────────────────────────
def scene_wild_1():
    W, H = 1500, 1000
    art = Art(W, H, seed=77)
    horizon = 0.535
    sun_x, sun_y = 0.632, 0.452

    art.sky([(0.0, "#1d2d4d"), (0.16, "#415577"), (0.32, "#8a7b96"), (0.43, "#d79b92"),
             (0.50, "#f7ba90"), (horizon, "#ffdcb0"), (1, "#ffdcb0")],
            sun=(sun_x, 0.48), sun_col="#ffb48a", sun_intensity=0.82)
    art.clouds(2, "#566282", "#ffb99b", sun=(sun_x, 0.48), coverage=0.56, softness=0.12, strength=0.7,
               base=(3.2, 2.4), y_fade=(0.01, 0.535), aspect=W / H)
    draw_sun_disc(art, sun_x, sun_y, 0.030, "#fff4df", "#ffb184", 0.85)

    # layered alpine ridges
    far = art.ridge_line(0.512, 0.05, seed=11, rough=0.56, peaks=[(0.20, 0.10, 0.10), (0.48, 0.14, 0.085), (0.79, 0.09, 0.08)], freq=3.0)
    art.ridge(far, "#7383a6", "#a992a2", seed=11, light_col="#f4b59a", shadow_col="#50628a", light_x=0.64,
              snow=(0.05, 0.55, "#ffe8d9", "#92a6c8"), haze="#f2b69d", haze_amt=0.32, texture=0.11, bottom=horizon)
    main = art.ridge_line(0.517, 0.032, seed=12, rough=0.64, freq=3.1,
                          peaks=[(0.375, 0.255, 0.085), (0.565, 0.175, 0.07), (0.835, 0.225, 0.09), (0.13, 0.095, 0.07), (0.70, 0.10, 0.055)])
    art.ridge(main, "#3b5072", "#293d5c", seed=12, light_col="#f8bb9e", shadow_col="#263b5c", light_x=0.64,
              snow=(0.07, 0.52, "#fff3e4", "#8ba5ca"), haze="#d6a09f", haze_amt=0.08, texture=0.21, bottom=horizon)
    near = art.ridge_line(0.531, 0.02, seed=13, rough=0.55, peaks=[(0.03, 0.06, 0.08), (0.97, 0.065, 0.07)], freq=3.4)
    art.ridge(near, "#223b4d", "#172d3d", seed=13, light_col="#b68477", shadow_col="#122736", light_x=0.64,
              texture=0.2, bottom=horizon + 0.02)

    # morning mist hugging the base of the peaks
    art.fog_band(cy=horizon - 0.004, height=0.026, col="#ffddc2", strength=0.55, seed=5)
    art.fog_band(cy=horizon - 0.03, height=0.02, col="#f2c0ad", strength=0.26, seed=6)

    # far-shore pine clusters (drawn before the reflection so they mirror)
    rng = np.random.default_rng(771)
    px = np.concatenate([np.linspace(0.165, 0.345, 13), np.linspace(0.47, 0.80, 19), np.linspace(0.84, 0.93, 4)])
    base_at = art.ridge_line(0.531, 0.02, seed=13, rough=0.55, peaks=[(0.03, 0.06, 0.08), (0.97, 0.065, 0.07)], freq=3.4)
    by = np.array([base_at[min(W - 1, int(x * (W - 1)))] + 0.004 for x in px], dtype=np.float32)
    hts = rng.uniform(0.032, 0.07, len(px))
    wds = rng.uniform(0.022, 0.032, len(px))
    art.pines(px, by, hts, wds, "#153338", seed=17, alpha=0.95, jitter=0.25,
              color_fn=lambda i, x: ["#17363b", "#123035", "#204247"][i % 3])

    # cabin with glowing window on the shore
    cx, c_base = 0.398, horizon - 0.001
    def draw_cabin_scene(d, w, h, layer):
        gable_house(d, cx * w, c_base * h + 2, 122, 43, "#3b363d", "#222c3b", trim="#d9c7a8", lit_ratio=1.0,
                    rng=np.random.default_rng(71), windows=2, door=True, roof_h=36)
        # chimney + smoke
        chx = cx * w - 24
        chy = c_base * h - 56
        d.rectangle([chx - 6, chy - 22, chx + 7, chy + 4], fill=(98, 74, 74, 255))
        d.rectangle([chx - 9, chy - 25, chx + 10, chy - 18], fill=(40, 50, 62, 255))
        for i, (ox, oy, rr, aa) in enumerate([(-14, -32, 10, 68), (-28, -52, 15, 52), (-20, -76, 20, 38), (-42, -102, 26, 26)]):
            d.ellipse([chx + ox - rr, chy + oy - rr, chx + ox + rr, chy + oy + rr], fill=(236, 220, 214, aa))
        # little jetty
        d.line([(cx * w + 58, c_base * h + 2), (cx * w + 150, c_base * h + 15)], fill=(24, 30, 34, 235), width=5)
        for sx in (cx * w + 78, cx * w + 104, cx * w + 130):
            d.line([(sx, c_base * h + 4 + (sx - cx * w - 58) * 0.14), (sx, c_base * h + 22 + (sx - cx * w - 58) * 0.14)], fill=(20, 26, 30, 230), width=3)
    art.overlay(draw_cabin_scene, blur=0.55)
    art.add_glow(cx, (c_base * H - 30) / H, 0.085, 0.06, "#ffbd70", 0.34, 1.7)
    art.add_glow((cx * W - 12) / W, (c_base * H - 20) / H, 0.028, 0.026, "#ffd28a", 0.5, 1.9)

    # mirror the whole upper scene into the lake
    mirror_reflection(art, horizon, wave=0.0032, wave_freq=5.2, blur_amt=0.42, tint="#123349", tint_amt=0.3, brightness=0.84)

    # lake surface accents
    water_streaks(art, horizon, seed=3, count=120, col_light="#ffe3c4", col_dark="#0a2233", alpha_light=54, alpha_dark=74, min_len=36, max_len=210)
    art.add_glow(0.632, horizon + 0.045, 0.075, 0.075, "#ffd4a2", 0.24, 1.6)
    sparkle = [(0.632 + (np.sin(i * 2.4) * 0.03), horizon + 0.012 + i * 0.018, 0.008 + (i % 3) * 0.004, "#ffe1b8", 0.55 - i * 0.03) for i in range(9)]
    glow_dots(art, sparkle, blur_frac=0.006, strength=0.85)
    art.add_glow(cx, horizon + 0.03, 0.075, 0.036, "#ffbe72", 0.28, 1.6)
    art.fog_band(cy=horizon + 0.032, height=0.028, col="#f4dccf", strength=0.26, seed=7)
    art.fog_band(cy=horizon + 0.10, height=0.045, col="#a9bece", strength=0.16, seed=8)

    # foreground banks & framing pines
    left_bank = [(-0.04, 0.885), (0.035, 0.845), (0.105, 0.875), (0.148, 0.95), (0.175, 1.06), (-0.04, 1.06)]
    art.paint_poly(left_bank, "#30463a", "#081817", seed=31, tex=0.26, light_col="#a8875f", shadow_col="#0a1b1b", light_x=0.65,
                   rim_col="#ffc09a", rim_strength=0.42, rim_px=3, rim_blur=2.2, edge_side="top")
    right_bank = [(0.855, 0.955), (0.915, 0.90), (0.985, 0.875), (1.06, 0.87), (1.06, 1.06), (0.81, 1.06)]
    art.paint_poly(right_bank, "#2b4137", "#071514", seed=32, tex=0.26, light_col="#977a58", shadow_col="#091818", light_x=0.65,
                   rim_col="#ffbd96", rim_strength=0.36, rim_px=3, rim_blur=2.2, edge_side="top")
    # shoreline grass tufts
    rng_g = np.random.default_rng(773)
    def draw_reeds(d, w, h, layer):
        for _ in range(170):
            side = rng_g.random() < 0.5
            x = (rng_g.uniform(-0.01, 0.16) if side else rng_g.uniform(0.86, 1.01)) * w
            top_y = (0.87 + (0.0 if x < w / 2 else -0.02) + rng_g.uniform(-0.02, 0.05)) * h
            base_y = top_y + rng_g.uniform(0.06, 0.14) * h
            col = C("#b8956b") if rng_g.random() < 0.3 else C("#173635")
            cc = tuple(int(v * 255) for v in col) + (int(rng_g.uniform(80, 170)),)
            d.line([(x, base_y), (x + rng_g.uniform(-0.018, 0.018) * w, base_y - rng_g.uniform(0.05, 0.14) * h)], fill=cc, width=int(rng_g.integers(2, 5)))
    art.overlay(draw_reeds, blur=0.8)

    # framing pines, left and right
    p_x = np.array([0.028, 0.065, 0.098, 0.125, 0.965, 0.992], dtype=np.float32)
    p_by = np.array([1.01, 1.0, 1.02, 1.03, 1.02, 1.01], dtype=np.float32)
    p_h = [0.58, 0.47, 0.37, 0.28, 0.36, 0.44]
    p_w = [0.10, 0.085, 0.07, 0.058, 0.062, 0.074]
    art.pines(p_x, p_by, p_h, p_w, "#0b2026", seed=35, alpha=0.98, jitter=0.18,
              color_fn=lambda i, x: ["#0c2228", "#0a1d23", "#102a2e"][i % 3])
    def draw_pine_rims(d, w, h, layer):
        for x, by, ht, wd in zip(p_x, p_by, p_h, p_w):
            pxp, basep, topp = x * w, by * h, (by - ht) * h
            # warm sunrise rim on the right flank
            d.line([(pxp + wd * w * 0.10, basep - ht * h * 0.22), (pxp + wd * w * 0.05, basep - ht * h * 0.58), (pxp, topp + ht * h * 0.08)],
                   fill=(255, 188, 148, 92), width=3)
    art.overlay(draw_pine_rims, blur=1.2)

    birds(art, [(0.755, 0.205, 0.55), (0.795, 0.185, 0.45), (0.72, 0.235, 0.4), (0.30, 0.18, 0.38)], col="#ffe9d6", alpha=0.62, scale=0.8)

    return art.save(os.path.join(OUT, "wild-1.webp"), quality=88,
                    preview=os.path.join(RAW, "wild-1.jpg"),
                    grain=0.014, vignette=0.32, bloom=0.28, bloom_thresh=0.72, contrast=1.06,
                    saturation=1.08, temperature=0.006)


# ────────────────────────────────────────────────────────────────
# 08 · 雾中盘山 (wild-2, 4:5) — winding autumn mountain road
# ────────────────────────────────────────────────────────────────
def scene_wild_2():
    W, H = 1200, 1500
    art = Art(W, H, seed=88)
    sun_x, sun_y = 0.69, 0.245

    art.sky([(0.0, "#21324f"), (0.13, "#515d7d"), (0.26, "#b18386"), (0.36, "#f2b58d"), (0.43, "#ffd3a0"), (1, "#ffd3a0")],
            sun=(sun_x, 0.28), sun_col="#ffb27c", sun_intensity=0.9)
    art.clouds(3, "#545f80", "#ffbc98", sun=(sun_x, 0.28), coverage=0.55, softness=0.12, strength=0.68,
               base=(3.2, 2.4), y_fade=(0.0, 0.43), aspect=W / H)
    draw_sun_disc(art, sun_x, sun_y, 0.033, "#fff2db", "#ffb27a", 0.85)

    # distant ridges
    far = art.ridge_line(0.385, 0.055, seed=4, rough=0.56, peaks=[(0.2, 0.11, 0.13), (0.58, 0.155, 0.13), (0.86, 0.10, 0.11)], freq=3.0)
    art.ridge(far, "#6f7494", "#b3929b", seed=4, light_col="#f3b699", shadow_col="#516084", light_x=0.68,
              snow=(0.035, 0.5, "#ffe8da", "#99a5c2"), haze="#f2b79a", haze_amt=0.36, texture=0.11, bottom=0.5)
    mid = art.ridge_line(0.475, 0.06, seed=5, rough=0.56, peaks=[(0.12, 0.12, 0.13), (0.82, 0.15, 0.13), (0.47, 0.05, 0.1)], freq=3.2)
    art.ridge(mid, "#3d5166", "#283e52", seed=5, light_col="#dc9e7b", shadow_col="#273c52", light_x=0.68,
              haze="#d6a18f", haze_amt=0.18, texture=0.2, bottom=0.66)

    # pine & larch forest on mid slopes
    rng = np.random.default_rng(881)
    xs_f = np.linspace(0.01, 0.99, 46)
    base_f = art.ridge_line(0.475, 0.06, seed=5, rough=0.56, peaks=[(0.12, 0.12, 0.13), (0.82, 0.15, 0.13), (0.47, 0.05, 0.1)], freq=3.2)
    by_f = np.array([base_f[min(W - 1, int(x * (W - 1)))] + rng.uniform(0.0, 0.055) for x in xs_f], dtype=np.float32)
    hts_f = rng.uniform(0.04, 0.085, len(xs_f))
    wds_f = rng.uniform(0.03, 0.05, len(xs_f))
    def forest_col(i, x):
        r = (i * 37 % 11) / 11.0
        if r > 0.64:
            return ["#d39443", "#b97432", "#e4b35a"][i % 3]
        return ["#1f4138", "#18352f", "#284a3f"][i % 3]
    art.pines(xs_f, by_f, hts_f, wds_f, "#1d3d35", seed=11, alpha=0.93, jitter=0.25, color_fn=forest_col)

    # valley fog
    art.fog_band(cy=0.465, height=0.035, col="#f2c5a5", strength=0.46, seed=6)
    art.fog_band(cy=0.555, height=0.045, col="#e5c1ad", strength=0.44, seed=7)
    art.fog_band(cy=0.615, height=0.036, col="#cfb8b5", strength=0.32, seed=8)

    # main hillside
    hill = art.ridge_line(0.665, 0.04, seed=8, rough=0.56, peaks=[(0.06, 0.06, 0.17), (0.94, 0.09, 0.18)], freq=2.8)
    art.ridge(hill, "#44563d", "#10231c", seed=8, light_col="#ca9862", shadow_col="#0f211b", light_x=0.68,
              texture=0.24, bottom=1.04, noise_base=(9, 7))

    # trees across the valley behind the road
    xs_b = np.sort(rng.uniform(0.01, 0.99, 42))
    by_b = np.array([hill[min(W - 1, int(x * (W - 1)))] + rng.uniform(0.025, 0.25) for x in xs_b], dtype=np.float32)
    hts_b = rng.uniform(0.045, 0.105, len(xs_b))
    wds_b = rng.uniform(0.034, 0.06, len(xs_b))
    art.pines(xs_b, by_b, hts_b, wds_b, "#1f3f35", seed=21, alpha=0.95, jitter=0.3, color_fn=forest_col)

    # winding mountain road
    def bez(p0, p1, p2, p3, n=40):
        t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        return ((1 - t) ** 3) * np.array(p0) + 3 * ((1 - t) ** 2) * t * np.array(p1) + 3 * (1 - t) * t * t * np.array(p2) + (t ** 3) * np.array(p3)

    seg1 = bez((0.02, 1.07), (0.34, 0.99), (0.88, 1.0), (0.775, 0.855), 46)
    seg2 = bez((0.775, 0.855), (0.705, 0.785), (0.40, 0.83), (0.245, 0.745), 44)
    seg3 = bez((0.245, 0.745), (0.135, 0.695), (0.42, 0.665), (0.655, 0.652), 44)
    road_pts = np.concatenate([seg1, seg2[1:], seg3[1:]], axis=0)

    def road_width(t):
        return 72.0 * (1.0 - t) ** 2.1 + 3.6

    road_with_markings(art, road_pts, road_width, surface="#20272c", edge_col="#f2e4ca", dash_col="#e9b45c",
                       edge_width=2.4, dash_every=0.05, dash_len=0.62)

    # road shoulder earth / lighter verge
    n = len(road_pts)
    px = road_pts[:, 0] * W
    py = road_pts[:, 1] * H
    dx = np.gradient(px); dy = np.gradient(py)
    ln = np.sqrt(dx * dx + dy * dy) + 1e-6
    nx = -dy / ln; ny = dx / ln

    # vintage car driving along the road
    ti = int(n * 0.43)
    cxp, cyp = px[ti], py[ti]
    tx, ty = dx[ti] / ln[ti], dy[ti] / ln[ti]
    sx, sy = nx[ti], ny[ti]
    scale_t = 1.0 - 0.45 * (ti / n)
    cl, cw = 23 * scale_t, 12.5 * scale_t

    def draw_car_shadow(d, w, h, layer):
        d.polygon([(cxp - tx * cl - sx * cw * 1.3 + 5, cyp - ty * cl - sy * cw * 1.3 + 9),
                   (cxp + tx * cl - sx * cw * 1.3 + 5, cyp + ty * cl - sy * cw * 1.3 + 9),
                   (cxp + tx * cl + sx * cw * 1.3 + 5, cyp + ty * cl + sy * cw * 1.3 + 9),
                   (cxp - tx * cl + sx * cw * 1.3 + 5, cyp - ty * cl + sy * cw * 1.3 + 9)], fill=(0, 0, 0, 150))
    art.overlay(draw_car_shadow, blur=5)

    def draw_car(d, w, h, layer):
        def P(f, s): return (cxp + tx * f + sx * s, cyp + ty * f + sy * s)
        body = [P(-cl, -cw), P(cl, -cw), P(cl + 2, cw), P(-cl, cw)]
        d.polygon(body, fill=(236, 214, 176, 255))
        cabin = [P(-cl * 0.54, -cw * 0.78), P(cl * 0.15, -cw * 0.72), P(cl * 0.28, cw * 0.72), P(-cl * 0.54, cw * 0.78)]
        d.polygon(cabin, fill=(247, 230, 200, 255))
        rw = [P(-cl * 0.42, -cw * 0.58), P(-cl * 0.05, -cw * 0.56), P(-cl * 0.05, cw * 0.56), P(-cl * 0.42, cw * 0.58)]
        d.polygon(rw, fill=(28, 46, 56, 255))
        for sf in (-cl * 0.58, cl * 0.6):
            for ss in (-cw * 0.98, cw * 0.98):
                wxp, wyp = P(sf, ss)
                d.ellipse([wxp - 5, wyp - 5, wxp + 5, wyp + 5], fill=(14, 16, 18, 255))
        d.line([P(-cl, -cw), P(cl, -cw)], fill=(255, 232, 188, 230), width=3)
    art.overlay(draw_car, blur=0.5)
    tl1 = (cxp - tx * cl + sx * cw * 0.62, cyp - ty * cl + sy * cw * 0.62)
    tl2 = (cxp - tx * cl - sx * cw * 0.62, cyp - ty * cl - sy * cw * 0.62)
    glow_dots(art, [(tl1[0] / W, tl1[1] / H, 0.0055, "#ff5a30", 1.0), (tl2[0] / W, tl2[1] / H, 0.0055, "#ff5a30", 1.0),
                    (tl1[0] / W, tl1[1] / H, 0.014, "#ff5a2e", 0.55), (tl2[0] / W, tl2[1] / H, 0.014, "#ff5a2e", 0.55)], blur_frac=0.008, strength=1.15)
    art.add_glow((cxp + tx * 58 * scale_t) / W, (cyp + ty * 58 * scale_t) / H, 0.075, 0.045, "#ffe0a3", 0.38, 1.6)

    # guardrail posts along the outer edge
    def draw_posts(d, w, h, layer):
        for i in range(18, n - 12, 6):
            t = i / (n - 1)
            half = road_width(t)
            rx = px[i] - nx[i] * (half + 7)
            ry = py[i] - ny[i] * (half + 7)
            hh = 10 + 24 * (1 - t)
            d.rectangle([rx - 2.5, ry - hh, rx + 2.5, ry + 4], fill=(26, 32, 32, 225))
            d.rectangle([rx - 3.5, ry - hh, rx + 3.5, ry - hh + 5], fill=(238, 224, 198, 215))
    art.overlay(draw_posts, blur=0.5)

    # low mist drifting over the road
    art.fog_band(cy=0.80, height=0.035, col="#e7c5ad", strength=0.15, seed=9)
    water_streaks(art, 0.62, seed=10, count=26, col_light="#f3dcc4", col_dark="#172a24", alpha_light=28, alpha_dark=35, min_len=70, max_len=230, y_end=1.0)

    # foreground golden larch trees framing the road
    xs_fore = np.array([0.045, 0.095, 0.15, 0.865, 0.925, 0.975], dtype=np.float32)
    by_fore = np.array([1.04, 1.02, 1.06, 1.03, 1.02, 1.06], dtype=np.float32)
    ht_fore = [0.33, 0.42, 0.27, 0.38, 0.46, 0.33]
    wd_fore = [0.085, 0.10, 0.07, 0.095, 0.115, 0.085]
    larch_palette = ["#d99a40", "#c98236", "#e6b65d", "#b97030"]
    art.pines(xs_fore, by_fore, ht_fore, wd_fore, "#c98a3a", seed=31, alpha=0.97, jitter=0.24,
              color_fn=lambda i, x: larch_palette[i % len(larch_palette)])
    # soften foreground larch silhouettes with warm backlight
    art.add_glow(0.88, 0.74, 0.24, 0.2, "#ffb36c", 0.22, 1.5)

    # autumn meadow details at the bottom edges
    grass_and_flowers(art, 0.905, 1.01, seed=35, count=28, grass_count=220, flower_scale=0.75,
                      palette=("#e1a34c", "#f1cc8d", "#c76e3c", "#f4e7d2"))
    art.fog_band(cy=0.99, height=0.025, col="#e4c1a7", strength=0.16, seed=12)

    birds(art, [(0.47, 0.175, 0.5), (0.515, 0.155, 0.42), (0.55, 0.185, 0.34)], col="#ffe6cf", alpha=0.55, scale=0.75)

    return art.save(os.path.join(OUT, "wild-2.webp"), quality=88,
                    preview=os.path.join(RAW, "wild-2.jpg"),
                    grain=0.015, vignette=0.35, bloom=0.26, bloom_thresh=0.72, contrast=1.06,
                    saturation=1.12, temperature=0.012)


# ────────────────────────────────────────────────────────────────
# 09 · 风和野花 (wild-3, 3:2) — backlit wildflower meadow
# ────────────────────────────────────────────────────────────────
def draw_lupines(art, count=20, seed=1, palette=("#8d79c7", "#a88ede", "#c19aec", "#e7b5dd")):
    rng = np.random.default_rng(art.seed * 311 + seed + 5)
    w, h = art.w, art.h

    def draw(d, w, h, layer):
        order = np.argsort(rng.random(count))
        for idx in order:
            depth = rng.uniform(0.42, 1.0)
            x = rng.uniform(0.02, 0.98) * w
            base_y = (0.76 + 0.25 * rng.random()) * h
            base_depth = (base_y / h - 0.76) / 0.25
            stem_h = (0.10 + 0.16 * base_depth) * h * rng.uniform(0.8, 1.15)
            sway = rng.uniform(-0.025, 0.025) * w + 0.01 * w * math.sin(idx)
            top_x, top_y = x + sway, base_y - stem_h
            lw = max(2, int(round((2.2 + 3.0 * base_depth) * min(w, h) / 1000)))
            d.line([(x, base_y), (x + sway * 0.4, base_y - stem_h * 0.5), (top_x, top_y)], fill=(38, 68, 44, 225), width=lw, joint="curve")
            col = C(palette[int(rng.integers(0, len(palette)))])
            # color grade toward warm backlit tone
            col = np.clip(col * 0.85 + C("#ffd59b") * 0.2, 0, 1)
            tiers = int(rng.integers(9, 15))
            cluster_len = stem_h * 0.46
            for ti in range(tiers):
                t = ti / (tiers - 1)
                cy = top_y + cluster_len * t
                cx = top_x - sway * 0.6 * t
                spread = (0.006 + 0.012 * math.sin(t * math.pi)) * w * (0.65 + 0.55 * base_depth)
                for s in (-1, 1):
                    if rng.random() < 0.12:
                        continue
                    px_ = cx + s * spread * rng.uniform(0.6, 1.1)
                    py_ = cy + rng.uniform(-0.004, 0.004) * h
                    rx_ = (0.006 + 0.009 * base_depth) * w * (1.0 - 0.35 * abs(t - 0.55))
                    ry_ = rx_ * 1.15
                    # darker rim then brighter petal
                    d.ellipse([px_ - rx_, py_ - ry_, px_ + rx_, py_ + ry_], fill=tuple(int(v * 255) for v in col * 0.8) + (235,))
                    d.ellipse([px_ - rx_ * 0.72, py_ - ry_ * 0.72, px_ + rx_ * 0.72, py_ + ry_ * 0.72], fill=tuple(int(v * 255) for v in np.clip(col * 1.1 + 0.05, 0, 1)) + (235,))
            # tip bud
            d.ellipse([top_x - 0.006 * w, top_y - 0.012 * h, top_x + 0.006 * w, top_y + 0.006 * h], fill=tuple(int(v * 255) for v in np.clip(col * 1.16 + 0.06, 0, 1)) + (245,))

    art.overlay(draw, blur=0.8)


def scene_wild_3():
    W, H = 1500, 1000
    art = Art(W, H, seed=99)
    sun_x, sun_y = 0.695, 0.452

    art.sky([(0.0, "#2a4068"), (0.18, "#5f6f96"), (0.34, "#b18c9c"), (0.47, "#eaa77f"),
             (0.57, "#ffcd87"), (0.62, "#ffda9e"), (1, "#ffda9e")],
            sun=(sun_x, 0.50), sun_col="#ffb35b", sun_intensity=1.05)
    art.clouds(4, "#5d6289", "#ffb98a", sun=(sun_x, 0.46), coverage=0.54, softness=0.13, strength=0.76,
               base=(3.4, 2.3), y_fade=(0.0, 0.60), aspect=W / H)
    art.clouds(9, "#7a5b79", "#ffd2a6", sun=(sun_x, 0.48), coverage=0.63, softness=0.07, strength=0.5,
               base=(5.4, 3.0), y_fade=(0.18, 0.60), aspect=W / H)
    draw_sun_disc(art, sun_x, sun_y, 0.046, "#fff5dd", "#ffb35c", 1.12)

    far = art.ridge_line(0.568, 0.042, seed=4, rough=0.55, peaks=[(0.14, 0.085, 0.16), (0.46, 0.06, 0.11), (0.85, 0.10, 0.15)], freq=2.8)
    art.ridge(far, "#6f7c9f", "#ab909f", seed=4, light_col="#f6b697", shadow_col="#5b688c", light_x=0.68,
              haze="#f4b691", haze_amt=0.48, texture=0.1, bottom=0.66)
    mid = art.ridge_line(0.612, 0.042, seed=5, rough=0.56, peaks=[(0.08, 0.07, 0.16), (0.58, 0.052, 0.12), (0.93, 0.075, 0.13)], freq=3.1)
    art.ridge(mid, "#415777", "#293e5b", seed=5, light_col="#e6a67e", shadow_col="#293d59", light_x=0.68,
              haze="#e7aa8d", haze_amt=0.22, texture=0.18, bottom=0.72)

    art.fog_band(cy=0.62, height=0.032, col="#ffd6ae", strength=0.56, seed=5)
    art.fog_band(cy=0.67, height=0.04, col="#f6caa3", strength=0.34, seed=6)

    # middle meadow hill with lone tree
    ridge_a = art.ridge_line(0.672, 0.026, seed=8, rough=0.55, peaks=[(0.35, 0.018, 0.2), (0.72, 0.022, 0.16)], freq=2.4)
    art.ridge(ridge_a, "#64704a", "#2a4332", seed=8, light_col="#f2c57b", shadow_col="#2c4636", light_x=0.68,
              texture=0.24, bottom=0.8)

    # lone tree silhouette on the right ridge
    tx_norm = 0.812
    tree_idx = min(W - 1, int(tx_norm * (W - 1)))
    ty = float(ridge_a[tree_idx]) - 0.002
    def draw_lone_tree(d, w, h, layer):
        cx, by = tx_norm * w, ty * h
        trunk_h = 0.055 * h
        trunk_col = (24, 34, 30, 255)
        d.polygon([(cx - 7, by + 2), (cx + 7, by + 2), (cx + 3, by - trunk_h), (cx - 4, by - trunk_h)], fill=trunk_col)
        d.line([(cx, by - trunk_h * 0.7), (cx - 0.035 * w, by - trunk_h * 1.25)], fill=trunk_col, width=6)
        d.line([(cx, by - trunk_h * 0.82), (cx + 0.038 * w, by - trunk_h * 1.32)], fill=trunk_col, width=6)
        blobs = [(0.0, -0.088, 0.062, 0.040), (-0.042, -0.075, 0.045, 0.032), (0.045, -0.078, 0.048, 0.033),
                 (-0.022, -0.108, 0.046, 0.031), (0.024, -0.112, 0.042, 0.030), (-0.058, -0.095, 0.032, 0.024), (0.064, -0.10, 0.03, 0.024)]
        for bx, byy, rx, ry in blobs:
            d.ellipse([cx + bx * w - rx * w, by + byy * h - ry * h, cx + bx * w + rx * w, by + byy * h + ry * h], fill=(30, 46, 37, 255))
        # warm backlit rim on the sunward (right/top) side
        for bx, byy, rx, ry in blobs[:5]:
            d.arc([cx + bx * w - rx * w + 2, by + byy * h - ry * h + 2, cx + bx * w + rx * w - 2, by + byy * h + ry * h - 2],
                  start=-70, end=70, fill=(228, 162, 86, 150), width=5)
    art.overlay(draw_lone_tree, blur=0.9)

    # second tiny bush left on ridge
    bx2 = 0.195 * W
    by2 = float(ridge_a[min(W - 1, int(bx2))]) * H + 3
    def draw_bush(d, w, h, layer):
        for (ox, oy, rx, ry, c) in [(-16, -10, 22, 15, "#2d4938"), (10, -17, 25, 17, "#243d31"), (28, -7, 18, 12, "#1e352c")]:
            d.ellipse([bx2 + ox - rx, by2 + oy - ry, bx2 + ox + rx, by2 + oy + ry], fill=tuple(int(v * 255) for v in C(c)) + (255,))
    art.overlay(draw_bush, blur=0.8)

    # backlight bloom & soft shafts across the valley
    art.add_glow(0.695, 0.505, 0.56, 0.32, "#ffc575", 0.22, 1.5)
    def draw_rays(d, w, h, layer):
        sx, sy = sun_x * w, sun_y * h
        for a0, a1, alpha in [(1.72, 1.95, 28), (1.98, 2.18, 22), (1.42, 1.62, 18)]:
            p1 = (sx + math.cos(a0) * w * 1.1, sy + math.sin(a0) * h * 1.2)
            p2 = (sx + math.cos(a1) * w * 1.1, sy + math.sin(a1) * h * 1.2)
            d.polygon([(sx, sy), p1, p2], fill=(255, 216, 150, alpha))
    art.light_layer(draw_rays, blur=28, strength=0.55, mode="screen")

    # foreground meadow
    ridge_b = art.ridge_line(0.70, 0.028, seed=9, rough=0.56, peaks=[(0.2, 0.02, 0.22), (0.78, 0.025, 0.18)], freq=2.2)
    art.ridge(ridge_b, "#64643d", "#172b20", seed=9, light_col="#e4ae62", shadow_col="#1d3528", light_x=0.68,
              texture=0.28, bottom=1.04, noise_base=(8, 7))
    # warm backlit patches on the grass
    art.add_glow(0.66, 0.80, 0.35, 0.12, "#d9a154", 0.22, 1.5)
    art.add_glow(0.32, 0.88, 0.3, 0.1, "#b8874c", 0.14, 1.5)

    # large blurred bokeh & pollen in the golden air
    rng_b = np.random.default_rng(991)
    bokeh = []
    for _ in range(34):
        x = rng_b.uniform(0.25, 0.98)
        y = rng_b.uniform(0.28, 0.82)
        r = rng_b.uniform(0.004, 0.018)
        col = rng_b.choice(["#ffd58f", "#ffb86e", "#fff0cf", "#f1c58a"])
        bokeh.append((x, y, r, col, rng_b.uniform(0.22, 0.6)))
    glow_dots(art, bokeh, blur_frac=0.012, strength=0.55)

    # foreground flowers, grasses & lupine spires
    grass_and_flowers(art, 0.695, 1.0, seed=31, count=155, grass_count=880,
                      palette=("#8c79c6", "#a88edc", "#f1c363", "#f6ebd4", "#e78058", "#c9a0e8"), flower_scale=1.2)
    draw_lupines(art, count=20, seed=33)

    # dark foreground grass framing at the very bottom corners
    rng_fg = np.random.default_rng(995)
    def draw_fg_blades(d, w, h, layer):
        for _ in range(95):
            x = (rng_fg.random() ** 1.8) * w if rng_fg.random() < 0.45 else (1 - rng_fg.random() ** 1.8) * w
            y = h * 1.01
            length = rng_fg.uniform(0.10, 0.26) * h
            lean = rng_fg.uniform(-0.09, 0.09) * w
            col = C("#12251a") if rng_fg.random() < 0.7 else C("#3d4b2c")
            c = tuple(int(v * 255) for v in col) + (int(rng_fg.uniform(150, 245)),)
            lw = int(rng_fg.integers(3, 9))
            d.line([(x, y), (x + lean * 0.45, y - length * 0.55), (x + lean, y - length)], fill=c, width=lw, joint="curve")
            if rng_fg.random() < 0.4:
                d.line([(x + lean * 0.6, y - length * 0.72), (x + lean + 8, y - length * 0.96)], fill=(234, 180, 102, 120), width=max(1, lw // 3))
    art.overlay(draw_fg_blades, blur=1.0)

    # bokeh flare ring near sun
    def draw_flare(d, w, h, layer):
        cx, cy, r = 0.61 * w, 0.50 * h, 0.045 * w
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 214, 150, 26))
    art.light_layer(draw_flare, blur=12, strength=0.7, mode="screen")

    birds(art, [(0.50, 0.245, 0.5), (0.54, 0.225, 0.42), (0.47, 0.28, 0.35)], col="#4d3a3a", alpha=0.55, scale=0.7)

    return art.save(os.path.join(OUT, "wild-3.webp"), quality=88,
                    preview=os.path.join(RAW, "wild-3.jpg"),
                    grain=0.015, vignette=0.32, bloom=0.3, bloom_thresh=0.7, contrast=1.05,
                    saturation=1.12, temperature=0.015)


# ────────────────────────────────────────────────────────────────
# 10 · 极光之下 (wild-4, 16:9) — aurora over mountain lake & glowing tent
# ────────────────────────────────────────────────────────────────
def scene_wild_4():
    W, H = 1600, 900
    art = Art(W, H, seed=101)
    horizon = 0.665

    art.sky([(0.0, "#040918"), (0.2, "#09142f"), (0.42, "#0f2548"), (0.58, "#17365a"), (horizon, "#1c425e"), (1, "#1c425e")])
    art.stars(count=780, y_max=0.66, seed=4, col="#f4efe2", brightness=1.05)
    art.milky_way(0.50, 0.24, 28, 0.62, 0.10, col="#8ea8d6", strength=0.22, seed=5)

    # faint violet/pink upper glow
    art.add_glow(0.62, 0.30, 0.55, 0.22, "#2f3c9c", 0.16, 1.5)

    ribbons = [
        dict(y=0.315, amp=0.085, freq=0.82, phase=0.5, amp2=0.036, thick=0.135, hem=0.022, ray_freq=34,
             color_top="#45f2b0", color_bottom="#14b8c9", strength=0.95, x0=0.01, x1=0.995, fade=0.14),
        dict(y=0.205, amp=0.06, freq=1.06, phase=2.4, amp2=0.03, thick=0.095, hem=0.012, ray_freq=40,
             color_top="#63f5a3", color_bottom="#9b6cff", strength=0.72, x0=0.16, x1=0.93, fade=0.18),
        dict(y=0.405, amp=0.05, freq=1.34, phase=4.1, amp2=0.02, thick=0.07, hem=0.01, ray_freq=46,
             color_top="#62f4c3", color_bottom="#397dff", strength=0.56, x0=0.30, x1=1.0, fade=0.2),
        dict(y=0.255, amp=0.04, freq=1.62, phase=1.2, amp2=0.02, thick=0.06, hem=0.0, ray_freq=52,
             color_top="#a878ff", color_bottom="#6b4dd6", strength=0.32, x0=0.02, x1=0.62, fade=0.22),
    ]
    art.aurora(ribbons, seed=7, strength=0.95)
    # a second, softer pass for a luminous halo
    glow_layer = art.blur(np.clip(art.img - 0.2, 0, 1), 0.02)
    art.screen(glow_layer, 0.15)

    # distant mountains
    far = art.ridge_line(0.622, 0.052, seed=11, rough=0.58, peaks=[(0.14, 0.095, 0.12), (0.40, 0.06, 0.09), (0.68, 0.12, 0.13), (0.90, 0.08, 0.1)], freq=3.0)
    art.ridge(far, "#1c3352", "#10243c", seed=11, light_col="#3a6f7c", shadow_col="#0f233b", light_x=0.45,
              snow=(0.022, 0.58, "#9cc4d4", "#2b4f74"), haze="#1a6670", haze_amt=0.1, texture=0.17, bottom=horizon)
    left_ridge = art.ridge_line(0.668, 0.04, seed=12, rough=0.58, peaks=[(0.045, 0.095, 0.15), (0.25, 0.055, 0.09)], freq=3.4)
    art.ridge(left_ridge, "#0d1e33", "#081522", seed=12, light_col="#2d6a70", shadow_col="#081420", light_x=0.45,
              texture=0.2, bottom=horizon + 0.01)
    right_ridge = art.ridge_line(0.668, 0.045, seed=13, rough=0.58, peaks=[(0.865, 0.095, 0.14), (0.985, 0.07, 0.08)], freq=3.4)
    art.ridge(right_ridge, "#0d1e33", "#081522", seed=13, light_col="#2b656c", shadow_col="#081420", light_x=0.45,
              texture=0.2, bottom=horizon + 0.01)

    # pine silhouettes along the far shore
    rng = np.random.default_rng(1011)
    xs_p = np.concatenate([np.linspace(0.30, 0.42, 8), np.linspace(0.47, 0.69, 13)])
    base_p = np.minimum(left_ridge, far)
    by_p = np.array([0.667 + rng.uniform(-0.002, 0.003) for _ in xs_p], dtype=np.float32)
    art.pines(xs_p, by_p, rng.uniform(0.035, 0.07, len(xs_p)), rng.uniform(0.025, 0.04, len(xs_p)), "#06121d", seed=15, alpha=0.97,
              color_fn=lambda i, x: ["#06131e", "#081824", "#05101a"][i % 3])

    # tiny glowing tent on the shore
    tent_x, tent_base = 0.375, 0.666
    def draw_tent(d, w, h, layer):
        cx, by = tent_x * w, tent_base * h
        tw, th = 46, 34
        # ground shadow
        d.ellipse([cx - tw * 1.3, by - 4, cx + tw * 1.6, by + 10], fill=(4, 9, 14, 190))
        # tent body outer orange
        d.polygon([(cx - tw, by), (cx - 2, by - th), (cx + tw * 1.05, by)], fill=(240, 148, 62, 255))
        # lit inner face
        d.polygon([(cx - tw * 0.58, by), (cx - 2, by - th), (cx + tw * 0.45, by)], fill=(255, 203, 112, 255))
        # door triangle
        d.polygon([(cx - tw * 0.20, by), (cx - 2, by - th * 0.62), (cx + tw * 0.17, by)], fill=(255, 238, 190, 255))
        d.line([(cx - 2, by - th), (cx + tw * 1.12, by + 2)], fill=(122, 72, 42, 255), width=2)
        d.line([(cx - tw * 1.06, by + 1), (cx - tw * 1.3, by + 4)], fill=(122, 72, 42, 255), width=2)
        # tiny campfire beside tent
        d.ellipse([cx + tw * 1.45, by - 7, cx + tw * 1.8, by + 3], fill=(255, 176, 78, 255))
    art.overlay(draw_tent, blur=0.6)

    # mirror the mountains, aurora, stars & tent into the lake
    mirror_reflection(art, horizon, wave=0.0026, wave_freq=4.6, blur_amt=0.5, tint="#07192c", tint_amt=0.34, brightness=0.82)

    # lake surface ripples & glows
    water_streaks(art, horizon, seed=3, count=150, col_light="#8fe8cf", col_dark="#04101f", alpha_light=34, alpha_dark=70, min_len=40, max_len=250)
    water_streaks(art, horizon, seed=4, count=60, col_light="#d7b8ff", col_dark="#061425", alpha_light=22, alpha_dark=55, min_len=30, max_len=160)
    art.add_glow(tent_x, horizon + 0.04, 0.065, 0.055, "#ffad5c", 0.46, 1.6)
    glow_dots(art, [(tent_x, horizon + 0.022, 0.006, "#ffd18a", 0.9), (tent_x + 0.022, horizon + 0.03, 0.009, "#ffab5a", 0.6),
                    (tent_x - 0.02, horizon + 0.028, 0.007, "#ffab5a", 0.5)], blur_frac=0.007, strength=1.0)
    art.fog_band(cy=horizon + 0.003, height=0.012, col="#2d7280", strength=0.28, seed=21)

    # framing: lakeside stones & dark reeds in the foreground corners
    left_fg = [(-0.04, 0.93), (0.05, 0.90), (0.15, 0.92), (0.22, 0.975), (0.25, 1.06), (-0.04, 1.06)]
    art.paint_poly(left_fg, "#0e2230", "#030a12", seed=41, tex=0.25, light_col="#23505b", shadow_col="#05101a", light_x=0.5,
                   rim_col="#3a8a8c", rim_strength=0.32, rim_px=3, rim_blur=2.2, edge_side="top")
    right_fg = [(0.83, 0.955), (0.92, 0.905), (1.06, 0.89), (1.06, 1.06), (0.78, 1.06)]
    art.paint_poly(right_fg, "#0d202d", "#030910", seed=42, tex=0.25, light_col="#1f4955", shadow_col="#040e17", light_x=0.5,
                   rim_col="#357f84", rim_strength=0.28, rim_px=3, rim_blur=2.2, edge_side="top")

    # very dark pines framing the left edge
    p_x = np.array([0.02, 0.055, 0.09], dtype=np.float32)
    p_by = np.array([1.03, 1.03, 1.04], dtype=np.float32)
    art.pines(p_x, p_by, [0.55, 0.45, 0.32], [0.095, 0.08, 0.06], "#040d16", seed=45, alpha=0.98, jitter=0.2,
              color_fn=lambda i, x: ["#050f19", "#040c15", "#06121c"][i % 3])
    def draw_pine_rims(d, w, h, layer):
        for x, by, ht, wd in zip(p_x, p_by, [0.55, 0.45, 0.32], [0.095, 0.08, 0.06]):
            pxp, basep, topp = x * w, by * h, (by - ht) * h
            d.line([(pxp + wd * w * 0.08, basep - ht * h * 0.2), (pxp + wd * w * 0.03, basep - ht * h * 0.55), (pxp, topp + ht * h * 0.08)],
                   fill=(74, 186, 174, 58), width=3)
    art.overlay(draw_pine_rims, blur=1.4)

    # reeds silhouette bottom-right
    rng_r = np.random.default_rng(1055)
    def draw_reeds(d, w, h, layer):
        for _ in range(55):
            x = rng_r.uniform(0.82, 1.01) * w
            base = 1.02 * h
            ht_ = rng_r.uniform(0.07, 0.17) * h
            lean = rng_r.uniform(-0.02, 0.03) * w
            d.line([(x, base), (x + lean * 0.4, base - ht_ * 0.55), (x + lean, base - ht_)], fill=(5, 13, 20, 225), width=int(rng_r.integers(2, 5)), joint="curve")
            if rng_r.random() < 0.3:
                d.line([(x + lean * 0.7, base - ht_ * 0.8), (x + lean + 3, base - ht_ * 0.98)], fill=(60, 146, 140, 80), width=2)
    art.overlay(draw_reeds, blur=0.7)

    # fine stars reflected + subtle moonless horizon haze
    art.add_glow(0.55, horizon - 0.01, 0.48, 0.035, "#2a7a7e", 0.16, 1.4)

    return art.save(os.path.join(OUT, "wild-4.webp"), quality=88,
                    preview=os.path.join(RAW, "wild-4.jpg"),
                    grain=0.017, vignette=0.4, bloom=0.36, bloom_thresh=0.62, contrast=1.08,
                    saturation=1.18, temperature=-0.008, lift=(0.004, 0.006, 0.013))


# ────────────────────────────────────────────────────────────────
# 11 · 雨后巷灯 (glow-1, 4:5) — rain-washed old town alley at night
# ────────────────────────────────────────────────────────────────
def _rgba(c, a=255):
    c = np.clip(C(c), 0, 1)
    return (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), int(a))


def _ell2(d, p0, p1, **kw):
    d.ellipse([min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])], **kw)


def _poly(d, pts, col, a=255, outline=None, width=1):
    px = [(x, y) for x, y in pts]
    fill = _rgba(col, a) if isinstance(col, str) or isinstance(col, np.ndarray) else col
    d.polygon(px, fill=fill)
    if outline:
        d.line(px + [px[0]], fill=_rgba(outline), width=width, joint="curve")


def _draw_window(d, pts, w, h, frame="#d9c5a4", mode="lit", inner="#ffbf68", glow="#ffd58d", mullions=True, arch=False, depth=1.0):
    """pts: 4 normalized corners TL, TR, BR, BL."""
    P = [(x * w, y * h) for x, y in pts]
    # outer frame
    d.line(P + [P[0]], fill=_rgba("#141a20"), width=int(9 * depth), joint="curve")
    d.line(P + [P[0]], fill=_rgba(frame, 215), width=int(4 * depth), joint="curve")
    # inset corners
    cx = sum(p[0] for p in P) / 4
    cy = sum(p[1] for p in P) / 4
    def inset(p, k):
        return (p[0] + (cx - p[0]) * k, p[1] + (cy - p[1]) * k)
    Q = [inset(p, 0.06) for p in P]
    if mode == "lit":
        d.polygon(Q, fill=_rgba(inner))
        # brighter upper-left pane, deeper lower-right pane
        d.polygon([Q[0], Q[1], inset(Q[2], -0.22), inset(Q[3], -0.22)], fill=_rgba(glow, 150))
        d.polygon([Q[3], Q[2], inset(Q[2], 0.3), inset(Q[3], 0.3)], fill=_rgba("#c16036", 80))
        # warm inner hotspot
        hs = inset(P[0], 0.42)
        r = abs(P[2][0] - P[0][0]) * 0.22
        d.ellipse([hs[0] - r, hs[1] + (P[3][1] - P[0][1]) * 0.15, hs[0] + r, hs[1] + (P[3][1] - P[0][1]) * 0.15 + r * 1.3], fill=_rgba("#fff1c8", 175))
    elif mode == "dim":
        d.polygon(Q, fill=_rgba("#8f6d4e"))
        d.polygon([Q[0], Q[1], inset(Q[2], 0.42), inset(Q[3], 0.42)], fill=_rgba("#d6a470", 140))
        hm = inset(P[0], 0.5)
        r = abs(P[2][0] - P[0][0]) * 0.16
        d.ellipse([hm[0] - r, hm[1] - r, hm[0] + r, hm[1] + r], fill=_rgba("#ffd28c", 130))
    else:
        d.polygon(Q, fill=_rgba("#122b3b"))
        # sky reflection diagonal streak
        d.polygon([Q[0], inset(Q[1], 0.05), inset(Q[2], 0.48), Q[3]], fill=_rgba("#27556a", 125))
        d.polygon([inset(Q[0], 0.25), inset(Q[1], 0.60), inset(Q[2], 0.8), inset(Q[3], 0.5)], fill=_rgba("#9d7759", 42))
    if mullions:
        # horizontal + vertical bars
        d.line([inset(P[0], 0.18), inset(P[1], 0.18)], fill=_rgba("#1b2228", 220), width=max(2, int(4 * depth)))
        Mt = inset(P[0], 0.22)
        Mb = inset(P[3], 0.22)
        d.line([Mt, Mb], fill=_rgba("#1b2228", 220), width=max(2, int(4 * depth)))
        mh0 = ((inset(P[0], 0.24))[0], (inset(P[0], 0.24))[1] * 0.42 + (inset(P[3], 0.24))[1] * 0.58)
        mh1 = ((inset(P[1], 0.24))[0], (inset(P[1], 0.24))[1] * 0.42 + (inset(P[2], 0.24))[1] * 0.58)
        d.line([mh0, mh1], fill=_rgba("#1b2228", 200), width=max(2, int(3 * depth)))


def scene_glow_1():
    W, H = 1200, 1500
    art = Art(W, H, seed=111)
    vp = (0.51, 0.515)

    # deep blue-hour backdrop + distant glow at the end of the lane
    art.sky([(0.0, "#050b18"), (0.25, "#0c1f33"), (0.5, "#153843"), (0.62, "#234a4b"), (1.0, "#071017")])
    art.add_glow(vp[0], vp[1] + 0.01, 0.19, 0.17, "#ffb265", 0.52, 1.55)
    art.add_glow(vp[0], vp[1] + 0.005, 0.065, 0.06, "#ffe2b2", 0.72, 1.8)

    # distant end building with a glowing archway
    def draw_far_arch(d, w, h, layer):
        cx, cy = vp[0] * w, vp[1] * h
        d.rectangle([cx - 58, cy - 86, cx + 56, cy + 50], fill=(18, 33, 44, 255))
        d.polygon([(cx - 66, cy - 86), (cx, cy - 120), (cx + 64, cy - 86)], fill=(13, 25, 36, 255))
        # lit arch
        d.pieslice([cx - 24, cy - 40, cx + 22, cy + 12], start=180, end=360, fill=(255, 198, 118, 255))
        d.rectangle([cx - 24, cy - 14, cx + 22, cy + 34], fill=(255, 183, 102, 255))
        # tiny windows
        for wx, wy in [(-42, -56), (30, -52), (-40, -6), (32, -6)]:
            d.rectangle([cx + wx, cy + wy, cx + wx + 10, cy + wy + 14], fill=(255, 204, 128, 230))
        # distant awning silhouette
        d.polygon([(cx - 30, cy + 6), (cx + 28, cy + 6), (cx + 34, cy + 16), (cx - 36, cy + 16)], fill=(16, 26, 34, 255))
    art.overlay(draw_far_arch, blur=1.2)

    # ground base (wet cobbles)
    ground_pts = [(0.0, 0.862), (0.43, 0.574), (0.468, 0.545), (0.552, 0.545), (0.59, 0.570), (1.0, 0.82), (1.0, 1.03), (0.0, 1.03)]
    gmask = art.poly_mask(ground_pts, blur_px=1.2)
    gy = np.clip((art.Y - 0.545) / 0.485, 0.0, 1.0)
    gc = C("#365a5e")[None, None, :] * (1.0 - gy[..., None]) + C("#0a131b")[None, None, :] * (gy[..., None] ** 0.8)
    # teal sky reflection + warm glow from alley end
    gc = gc + (np.exp(-((art.X - vp[0]) / (0.05 + 0.15 * gy)) ** 2) * (1.0 - gy * 0.35) * 0.55)[..., None] * C("#ffbb72")[None, None, :]
    gc = gc + (np.exp(-((art.X - vp[0]) / (0.08 + 0.22 * gy)) ** 2) * (1.0 - gy * 0.4) * 0.24)[..., None] * C("#4b9ea0")[None, None, :]
    gn = art.noise(1101, 5, (5, 18), 0.58)
    gc = gc * (0.84 + 0.3 * gn[..., None])
    art.img = art.img * (1.0 - gmask[..., None]) + gc * gmask[..., None]

    # left wall
    left_wall = [(0.0, 0.012), (0.43, 0.44), (0.43, 0.574), (0.0, 0.862)]
    art.paint_poly(left_wall, "#1f3c49", "#4d4a43", seed=21, tex=0.2, light_col="#b07a52", shadow_col="#0a1a28", light_x=0.93,
                   noise_base=(6, 10))
    # right wall
    right_wall = [(1.0, 0.07), (0.59, 0.448), (0.59, 0.57), (1.0, 0.82)]
    art.paint_poly(right_wall, "#42354a", "#7d4f3f", seed=22, tex=0.22, light_col="#d48c59", shadow_col="#1b1a2b", light_x=0.06,
                   noise_base=(6, 10))
    # brick / plaster patches on the walls
    rng_w = np.random.default_rng(1111)
    def draw_plaster(d, w, h, layer):
        # left wall brick hints
        for _ in range(90):
            u = rng_w.random() ** 0.8
            side = rng_w.choice([-1, 1])
            y = rng_w.uniform(0.2, 0.82)
            if side < 0:
                x = u * 0.43
                if y > 0.86 - 0.667 * x or y < 0.012 + 0.985 * x:
                    continue
                bw, bh = rng_w.uniform(0.02, 0.045), rng_w.uniform(0.012, 0.02)
            else:
                x = 1 - u * 0.41
                xb0, yb0 = (x - 0.59) / 0.41, (1 - x) / 0.41
                ytop = 0.52 - 0.898 * (x - 0.51)
                ybot = 0.52 + 0.612 * (x - 0.51)
                if y > ybot or y < ytop:
                    continue
                bw, bh = rng_w.uniform(0.025, 0.055), rng_w.uniform(0.012, 0.02)
            col = C("#d39b6d") if rng_w.random() < 0.55 else C("#102838")
            d.rectangle([x * w, y * h, (x + bw * (1.6 if side < 0 else 1.0)) * w, (y + bh) * h],
                        fill=tuple(int(v * 255) for v in col) + (int(rng_w.uniform(16, 48)),))
        # exposed stone strip along the bottom of left wall (wainscot blocks)
        for k in range(8):
            xa = 0.012 + k * 0.052
            xb = xa + 0.047
            ya_t, yb_t = 0.862 - 0.667 * xa - 0.185, 0.862 - 0.667 * xb - 0.185
            ya_b, yb_b = 0.862 - 0.667 * xa - 0.012, 0.862 - 0.667 * xb - 0.012
            if k % 2 == 0:
                d.polygon([(xa * w, ya_t * h), (xb * w, yb_t * h), (xb * w, yb_b * h), (xa * w, ya_b * h)],
                          fill=(196, 150, 110, 22), outline=(10, 20, 28, 75))
    art.overlay(draw_plaster, blur=0.8)

    # local warm bounce light on walls (before details)
    art.add_glow(0.10, 0.42, 0.24, 0.26, "#ff9f57", 0.18, 1.8)
    art.add_glow(0.84, 0.44, 0.28, 0.28, "#ff9c54", 0.22, 1.8)
    art.add_glow(0.27, 0.48, 0.14, 0.13, "#ffad62", 0.13, 1.9)
    art.add_glow(vp[0], vp[1], 0.2, 0.16, "#ffb066", 0.13, 1.7)

    # wall architectural details (back to front)
    def draw_wall_details(d, w, h, layer):
        # rounded dark door on left with glowing transom
        door_pts = [(0.046, 0.652), (0.158, 0.612), (0.158, 0.756), (0.046, 0.812)]
        d.polygon([(x * w, y * h) for x, y in door_pts], fill=_rgba("#2b2021"))
        _poly(d, door_pts, "#2b2021")
        d.line([(0.046 * w, 0.652 * h), (0.158 * w, 0.612 * h), (0.158 * w, 0.756 * h), (0.046 * w, 0.812 * h), (0.046 * w, 0.652 * h)],
               fill=_rgba("#b99a78", 230), width=8, joint="curve")
        # door panels
        d.line([((0.088) * w, 0.66 * h), ((0.088) * w, 0.80 * h)], fill=(16, 14, 16, 200), width=5)
        d.line([(0.046 * w, 0.73 * h), (0.158 * w, 0.692 * h)], fill=(16, 14, 16, 200), width=5)
        # brass handle
        d.ellipse([0.128 * w, 0.706 * h, 0.140 * w, 0.724 * h], fill=_rgba("#f1c372"))
        # transom light
        transom = [(0.046, 0.598), (0.158, 0.567), (0.158, 0.615), (0.046, 0.655)]
        _draw_window(d, transom, w, h, frame="#d4ad7c", mode="lit", inner="#ffc16a", glow="#ffe0a2", mullions=False, depth=1.1)

        # large lit window (left near)
        L1 = [(0.038, 0.352), (0.142, 0.412), (0.142, 0.568), (0.038, 0.606)]
        _draw_window(d, L1, w, h, frame="#dcc7a4", mode="lit", inner="#ffb45d", glow="#ffe1a4", depth=1.3)
        # flower box under L1
        _poly(d, [(0.028, 0.612), (0.152, 0.57), (0.152, 0.596), (0.028, 0.642)], "#3a2b28")
        d.line([(0.028 * w, 0.612 * h), (0.152 * w, 0.57 * h)], fill=_rgba("#b99269", 220), width=4)
        # little plants in the flowerbox
        rng_f = np.random.default_rng(1102)
        for k in range(16):
            fx = rng_f.uniform(0.035, 0.148) * w
            fy = (0.612 - (fx / w - 0.028) * 0.34) * h - 3
            r = rng_f.uniform(8, 19)
            gc_ = ["#1f4436", "#2f5a40", "#17382e"][k % 3]
            d.ellipse([fx - r, fy - r * 1.15, fx + r, fy + r * 0.4], fill=_rgba(gc_, 235))
            if k % 3 == 0:
                fc = ["#ffb35c", "#e9643c", "#ffd68a"][k % 3 if k % 2 else 0]
                d.ellipse([fx - 5, fy - r * 1.35, fx + 5, fy - r * 1.35 + 11], fill=_rgba(fc, 235))

        # smaller lit window L2
        _draw_window(d, [(0.205, 0.452), (0.285, 0.486), (0.285, 0.566), (0.205, 0.578)], w, h, frame="#d2bd9c", mode="lit", inner="#ffb45f", glow="#ffe1a4", depth=1.0)
        # far tiny lit window L3
        _draw_window(d, [(0.343, 0.44), (0.392, 0.462), (0.392, 0.512), (0.343, 0.51)], w, h, frame="#b7a58d", mode="dim", depth=0.7, mullions=False)

        # upper dark windows with shutters
        L4 = [(0.112, 0.178), (0.228, 0.244), (0.228, 0.334), (0.112, 0.282)]
        _draw_window(d, L4, w, h, frame="#7a8887", mode="dark", depth=1.0)
        # shutters for L4
        _poly(d, [(0.075, 0.192), (0.112, 0.178), (0.112, 0.282), (0.075, 0.274)], "#28414b")
        _poly(d, [(0.228, 0.244), (0.262, 0.264), (0.262, 0.344), (0.228, 0.334)], "#223944")
        for k in range(5):
            t = (k + 1) / 6
            d.line([(0.08 * w, (0.198 + t * 0.075) * h), (0.108 * w, (0.19 + t * 0.088) * h)], fill=(8, 18, 26, 150), width=3)
            d.line([(0.232 * w, (0.255 + t * 0.082) * h), (0.259 * w, (0.266 + t * 0.072) * h)], fill=(8, 18, 26, 150), width=3)
        _draw_window(d, [(0.292, 0.302), (0.366, 0.344), (0.366, 0.404), (0.292, 0.372)], w, h, frame="#6b797c", mode="dark", depth=0.8, mullions=False)

        # RIGHT wall: big warm shop window
        R1 = [(0.758, 0.402), (0.912, 0.362), (0.912, 0.616), (0.758, 0.576)]
        # outer wooden frame
        _poly(d, [(0.744, 0.396), (0.922, 0.352), (0.922, 0.628), (0.744, 0.586)], "#352520")
        _draw_window(d, R1, w, h, frame="#e0b988", mode="lit", inner="#ffad52", glow="#ffe3ac", depth=1.6)
        # silhouettes of shelves & bottles inside the shop window
        for t in (0.32, 0.62):
            x0 = 0.764 + (0.918 - 0.764) * 0.0
            xa, xb = 0.764, 0.908
            ya = (0.402 + t * (0.576 - 0.402)) * h
            yb = (0.362 + t * (0.616 - 0.362)) * h
            d.line([(xa * w, ya + t * 12), (xb * w, yb + t * 12)], fill=(104, 54, 34, 170), width=5)
        for k in range(9):
            u = 0.08 + k * 0.095
            bx = (0.764 + u * 0.146) * w
            by = (0.405 + u * 0.17 + (0.56 + 0.08 * (k % 3))) * h * 0.56 + 0.54 * h
            # simpler explicit bottle positions within window
        bottles = [(0.795, 0.535, 14, 34), (0.822, 0.545, 11, 27), (0.848, 0.548, 15, 38), (0.878, 0.563, 11, 29),
                   (0.802, 0.606, 13, 30), (0.834, 0.614, 16, 36), (0.866, 0.622, 12, 28), (0.892, 0.633, 14, 30)]
        for bx, byy, bw, bh in bottles:
            d.rounded_rectangle([bx * w - bw / 2, byy * h - bh, bx * w + bw / 2, byy * h], radius=5, fill=(84, 42, 28, 150))
            d.rectangle([bx * w - bw * 0.2, byy * h - bh - 8, bx * w + bw * 0.2, byy * h - bh + 2], fill=(84, 42, 28, 150))
        # little hanging pendant lamp inside shop window
        d.line([(0.835 * w, 0.38 * h), (0.835 * w, 0.435 * h)], fill=(58, 34, 26, 190), width=3)
        d.ellipse([0.835 * w - 20, 0.435 * h - 8, 0.835 * w + 20, 0.435 * h + 22], fill=_rgba("#fff3ce", 230))

        # awning above the shop (striped)
        aw = [(0.742, 0.39), (0.932, 0.337), (0.956, 0.397), (0.762, 0.447)]
        _poly(d, aw, "#a84538")
        nstrip = 7
        for k in range(nstrip):
            t0, t1 = k / nstrip, (k + 0.5) / nstrip
            if k % 2 == 0:
                p0 = (0.742 + (0.932 - 0.742) * t0, 0.39 + (0.337 - 0.39) * t0)
                p1 = (0.742 + (0.932 - 0.742) * t1, 0.39 + (0.337 - 0.39) * t1)
                p2 = (p1[0] + 0.022, p1[1] + 0.056)
                p3 = (p0[0] + 0.021, p0[1] + 0.057)
                _poly(d, [p0, p1, p2, p3], "#e2c39f", 225)
        # awning scalloped valance
        for k in range(nstrip):
            t0, t1 = k / nstrip, (k + 1) / nstrip
            x0 = 0.762 + (0.956 - 0.762) * t0
            x1 = 0.762 + (0.956 - 0.762) * t1
            y0 = 0.447 + (0.397 - 0.447) * t0
            y1 = 0.447 + (0.397 - 0.447) * t1
            d.pieslice([x0 * w, (y0 - 0.01) * h, x1 * w, (y0 + 0.028) * h], start=0, end=180,
                       fill=_rgba("#8f3a30" if k % 2 == 0 else "#d4b490"))
        d.line([(0.742 * w, 0.39 * h), (0.932 * w, 0.337 * h)], fill=_rgba("#ffd49a", 150), width=5)

        # R2 lit window
        _draw_window(d, [(0.638, 0.462), (0.705, 0.445), (0.705, 0.553), (0.638, 0.558)], w, h, frame="#d2a779", mode="lit", inner="#ffb25e", glow="#ffe0a4", depth=1.0)
        # far R3 tiny window
        _draw_window(d, [(0.61, 0.443), (0.65, 0.434), (0.65, 0.50), (0.61, 0.504)], w, h, frame="#b8a184", mode="dim", depth=0.7, mullions=False)
        # upper windows on right
        _draw_window(d, [(0.786, 0.155), (0.89, 0.118), (0.89, 0.243), (0.786, 0.263)], w, h, frame="#806c6c", mode="dark", depth=1.0)
        _draw_window(d, [(0.662, 0.302), (0.724, 0.282), (0.724, 0.36), (0.662, 0.372)], w, h, frame="#76676e", mode="dim", depth=0.8, mullions=False)
        # shop door on far right
        dr = [(0.928, 0.565), (0.988, 0.593), (0.988, 0.786), (0.928, 0.764)]
        _poly(d, dr, "#2f2320")
        d.line([(x * w, y * h) for x, y in dr] + [(dr[0][0] * w, dr[0][1] * h)], fill=_rgba("#c9a376", 220), width=7, joint="curve")
        _poly(d, [(0.941, 0.59), (0.976, 0.606), (0.976, 0.70), (0.941, 0.688)], "#ffbd68", 220)
        d.line([(0.958 * w, 0.598 * h), (0.958 * w, 0.694 * h)], fill=(36, 28, 26, 200), width=4)
        d.line([(0.941 * w, 0.65 * h), (0.976 * w, 0.662 * h)], fill=(36, 28, 26, 200), width=4)

        # hanging sign bracket on right
        d.line([(0.725 * w, 0.385 * h), (0.792 * w, 0.37 * h)], fill=(22, 20, 22, 235), width=5)
        _poly(d, [(0.742, 0.392), (0.782, 0.382), (0.782, 0.425), (0.742, 0.433)], "#20303a")
        d.line([(0.742 * w, 0.392 * h), (0.782 * w, 0.382 * h)], fill=_rgba("#e3b67c", 200), width=3)
        d.ellipse([0.754 * w, 0.4 * h, 0.771 * w, 0.419 * h], fill=_rgba("#f3c373", 200))

        # drain pipe on far left
        d.line([(0.016 * w, 0.02 * h), (0.016 * w, 0.835 * h)], fill=(10, 18, 24, 220), width=7)
        d.line([(0.019 * w, 0.03 * h), (0.019 * w, 0.83 * h)], fill=(84, 110, 118, 80), width=2)

        # small ivy climbing the right wall near the far end
        rng_i = np.random.default_rng(1107)
        for _ in range(46):
            t = rng_i.random() ** 1.3
            x = (0.63 + 0.075 * math.sin(t * 2.4) + rng_i.uniform(-0.01, 0.01)) * w
            y = (0.475 + t * 0.12 + rng_i.uniform(-0.012, 0.012)) * h
            r = rng_i.uniform(3, 8)
            d.ellipse([x - r, y - r * 0.8, x + r, y + r * 0.8], fill=_rgba(["#1e3d33", "#2b5140", "#163329"][int(rng_i.integers(0, 3))], int(rng_i.uniform(120, 210))))

    art.overlay(draw_wall_details, blur=0.55)

    # glows from windows
    art.add_glow(0.092, 0.486, 0.14, 0.15, "#ffb25e", 0.27, 1.8)
    art.add_glow(0.092, 0.50, 0.05, 0.06, "#ffe4ae", 0.2, 2.0)
    art.add_glow(0.245, 0.515, 0.075, 0.07, "#ffb766", 0.18, 1.9)
    art.add_glow(0.835, 0.492, 0.22, 0.18, "#ffad54", 0.27, 1.8)
    art.add_glow(0.835, 0.495, 0.075, 0.075, "#ffe7b0", 0.2, 2.0)
    art.add_glow(0.67, 0.505, 0.07, 0.07, "#ffb765", 0.17, 1.9)
    art.add_glow(0.095, 0.63, 0.075, 0.045, "#ffc478", 0.18, 1.9)
    art.add_glow(0.955, 0.68, 0.055, 0.08, "#ffb665", 0.15, 1.9)

    # ground cobblestones in perspective
    rng_c = np.random.default_rng(1121)
    def cobble_x_bounds(y):
        if y < 0.574:
            t = (y - 0.548) / (0.574 - 0.548 + 1e-6)
            return (0.468 + (0.43 - 0.468) * np.clip(t, 0, 1), 0.552 + (0.59 - 0.552) * np.clip(t, 0, 1))
        left = 0.0 if y >= 0.862 else (0.862 - y) / (0.862 - 0.574) * 0.43
        right = 1.0 if y >= 0.82 else 0.59 + (y - 0.57) / (0.82 - 0.57) * 0.41
        return (left, right)

    def draw_cobbles(d, w, h, layer):
        y = 0.556
        row = 0
        while y < 1.01:
            t = (y - 0.55) / (1.01 - 0.55)
            xl, xr = cobble_x_bounds(y)
            span = xr - xl
            cells = max(3, int(round(2 + 9 * (t ** 0.75))))
            step = span / cells
            # horizontal seam
            pts = []
            for k in range(17):
                x = xl + span * k / 16
                pts.append((x * w, (y + 0.0025 * math.sin(k * 1.9 + row * 0.8 + x * 9)) * h))
            d.line(pts, fill=(2, 7, 11, int(70 + 60 * t)), width=max(2, int(2 + 4 * t)), joint="curve")
            # staggered vertical seams
            offset = 0.5 * step if row % 2 else 0.0
            for c in range(1, cells):
                xj = xl + c * step + offset * (step / max(step, 1e-6)) * 0.5
                if xj <= xl or xj >= xr:
                    continue
                yb = y + (1.01 - 0.55) / max(3, int(16 - 8 * t)) * 0.65 + 0.006
                xb_j = cobble_x_bounds(min(1.0, yb))[0] + (xj - xl) / span * (cobble_x_bounds(min(1.0, yb))[1] - cobble_x_bounds(min(1.0, yb))[0])
                d.line([(xj * w, (y + 0.002) * h), (xb_j * w, yb * h)], fill=(2, 7, 11, int(55 + 45 * t)), width=max(1, int(2 + 3 * t)))
                # subtle stone top highlight
                hl_x0 = xl + (c - 1) * step + 0.15 * step
                hl_x1 = xl + c * step - 0.12 * step
                if hl_x1 > hl_x0:
                    col_hl = (255, 196, 126) if (xj > 0.25 and xj < 0.82) else (128, 178, 180)
                    d.line([(hl_x0 * w, (y + 0.004) * h), (hl_x1 * w, (y + 0.004) * h)], fill=col_hl + (int(20 + 36 * t),), width=max(1, int(1 + 2 * t)))
            y += 0.013 + 0.05 * (t ** 1.35)
            row += 1
            if row > 60:
                break
    gmask_soft = art.blur(gmask, 0.004)
    # draw cobbles on a layer then mask by ground
    layer_c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_cobbles(ImageDraw.Draw(layer_c), W, H, layer_c)
    arr_c = np.asarray(layer_c, dtype=np.float32) / 255.0
    a_c = arr_c[..., 3:4] * gmask_soft[..., None]
    art.img = art.img * (1.0 - a_c) + arr_c[..., :3] * a_c * 1.0

    # vivid wet reflections of lights & windows on the street
    def draw_reflections_base(d, w, h, layer):
        def streak(cx, top_y, bot_y, half_w, col, a_top=120, a_bot=50):
            pts_l, pts_r = [], []
            n = 8
            for i in range(n + 1):
                t = i / n
                yy = top_y + (bot_y - top_y) * t
                ww = half_w * (0.55 + 0.9 * t)
                wob = 0.012 * w * math.sin(t * 8 + cx * 17)
                pts_l.append((cx * w - ww + wob, yy * h))
                pts_r.append((cx * w + ww + wob, yy * h))
            d.polygon(pts_l + pts_r[::-1], fill=_rgba(col, (a_top + a_bot) // 2))
        # golden columns from shop window & L1
        streak(0.835, 0.60, 0.99, 0.13 * w, "#ffab52", 130, 60)
        streak(0.80, 0.59, 0.9, 0.06 * w, "#ffe0a2", 130, 50)
        streak(0.885, 0.60, 0.88, 0.045 * w, "#ff8a3d", 110, 40)
        streak(0.12, 0.63, 0.96, 0.12 * w, "#ffb05b", 125, 55)
        streak(0.09, 0.64, 0.88, 0.05 * w, "#ffe2aa", 120, 45)
        streak(0.25, 0.59, 0.86, 0.065 * w, "#ffae60", 95, 40)
        streak(0.67, 0.58, 0.86, 0.065 * w, "#ffb261", 100, 40)
        streak(0.51, 0.56, 0.92, 0.09 * w, "#ffb66e", 95, 45)
        streak(0.53, 0.56, 0.8, 0.035 * w, "#ffe0ab", 90, 35)
        # cool teal slices from sky gap
        streak(0.38, 0.68, 1.0, 0.11 * w, "#3e8e92", 55, 25)
        streak(0.68, 0.70, 1.0, 0.08 * w, "#2f757c", 45, 22)
        # puddle glints
        d.ellipse([0.24 * w, 0.78 * h, 0.47 * w, 0.84 * h], fill=(255, 196, 122, 22))
        d.ellipse([0.55 * w, 0.885 * h, 0.9 * w, 0.96 * h], fill=(255, 182, 102, 26))

    refl_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_reflections_base(ImageDraw.Draw(refl_layer), W, H, refl_layer)
    refl_layer = refl_layer.filter(ImageFilter.GaussianBlur(radius=25))
    arr_r = np.asarray(refl_layer, dtype=np.float32) / 255.0
    a_r = arr_r[..., 3:4] * gmask_soft[..., None] * 0.78
    # screen blend so reflections glow without flattening cobbles
    scr = 1.0 - (1.0 - np.clip(art.img, 0, 1)) * (1.0 - np.clip(arr_r[..., :3] * a_r * 0.9, 0, 1))
    art.img = art.img * (1.0 - a_r * 0.46) + scr * (a_r * 0.46)

    # crisp horizontal wet shimmer strokes
    rng_s = np.random.default_rng(1125)
    def draw_shimmer(d, w, h, layer):
        for _ in range(95):
            y = rng_s.uniform(0.585, 0.99)
            t = (y - 0.55) / 0.45
            xl, xr = cobble_x_bounds(y)
            x = rng_s.uniform(xl, xr)
            ln = rng_s.uniform(14, 110) * (0.35 + t)
            warm = rng_s.random() < 0.68
            col = (255, 206, 138) if warm else (145, 200, 194)
            d.line([(x * w, y * h), (min(xr, x + ln / w) * w, y * h + rng_s.uniform(-2, 2))], fill=col + (int(rng_s.uniform(24, 92) * (0.45 + 0.55 * t)),), width=int(rng_s.integers(1, 4)))
    sh_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_shimmer(ImageDraw.Draw(sh_layer), W, H, sh_layer)
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=1.2))
    arr_s = np.asarray(sh_layer, dtype=np.float32) / 255.0
    a_s = arr_s[..., 3:4] * gmask_soft[..., None]
    art.screen(arr_s[..., :3] * a_s, 1.15)

    # lanterns, string lights & their halos
    rng_l = np.random.default_rng(1131)
    bulbs = []
    main_lanterns = [(0.135, 0.295, 24), (0.262, 0.388, 15), (0.342, 0.438, 10), (0.872, 0.255, 22), (0.752, 0.362, 15), (0.66, 0.425, 9)]
    # wall brackets + caps for the main lanterns
    def draw_lantern_bodies(d, w, h, layer):
        for (x, y, r) in main_lanterns:
            px, py = x * w, y * h
            side = -1 if x < 0.5 else 1
            # bracket arm to nearest wall
            wall_x = px + side * (r * 2.6 + 28)
            d.line([(px, py - r * 2.0), (px + side * r * 1.4, py - r * 2.0), (wall_x, py - r * 2.4)], fill=(14, 20, 24, 235), width=max(3, int(r * 0.22)))
            # chain
            d.line([(px, py - r * 2.0), (px, py - r * 1.25)], fill=(14, 20, 24, 235), width=max(2, int(r * 0.14)))
            # cap
            d.polygon([(px - r * 0.95, py - r * 1.05), (px, py - r * 1.65), (px + r * 0.95, py - r * 1.05)], fill=(24, 28, 30, 255))
            # lantern core (outer glass + hot centre)
            d.ellipse([px - r, py - r * 1.05, px + r, py + r * 1.05], fill=_rgba("#ffb352", 255))
            d.ellipse([px - r * 0.68, py - r * 0.78, px + r * 0.68, py + r * 0.78], fill=_rgba("#ffe5a4", 255))
            d.ellipse([px - r * 0.36, py - r * 0.44, px + r * 0.36, py + r * 0.44], fill=_rgba("#fffbea", 255))
            # cage bars
            d.arc([px - r, py - r * 1.05, px + r, py + r * 1.05], start=250, end=290, fill=(30, 28, 26, 170), width=max(2, int(r * 0.09)))
            # base
            d.rectangle([px - r * 0.36, py + r * 0.98, px + r * 0.36, py + r * 1.24], fill=(22, 24, 26, 255))
            bulbs.append((x, y, r))

        # string lights curves: cable + hanging bulbs
        strings = [((0.015, 0.105), (0.985, 0.045), 0.20, 11, 8.5), ((0.165, 0.245), (0.865, 0.19), 0.085, 10, 6.0), ((0.31, 0.365), (0.71, 0.33), 0.045, 8, 4.3)]
        for (p0, p1, sag, nb, r0) in strings:
            pts = []
            for i in range(61):
                t = i / 60
                x = p0[0] + (p1[0] - p0[0]) * t
                y = p0[1] + (p1[1] - p0[1]) * t + 4 * sag * t * (1 - t)
                pts.append((x * w, y * h))
            d.line(pts, fill=(10, 14, 18, 225), width=3, joint="curve")
            for k in range(nb):
                t = (k + 0.5) / nb
                x = p0[0] + (p1[0] - p0[0]) * t
                y = p0[1] + (p1[1] - p0[1]) * t + 4 * sag * t * (1 - t)
                r = r0 * (0.8 + 0.35 * math.sin(t * math.pi)) * (0.85 + 0.3 * rng_l.random())
                px, py = x * w, (y + (r * 1.4) / h) * h
                # socket
                d.rectangle([px - r * 0.28, py - r * 1.75, px + r * 0.28, py - r * 1.05], fill=(18, 22, 24, 255))
                # bulb outer + inner
                d.ellipse([px - r, py - r * 1.12, px + r, py + r * 1.12], fill=_rgba("#ffb24f", 255))
                d.ellipse([px - r * 0.64, py - r * 0.72, px + r * 0.64, py + r * 0.72], fill=_rgba("#ffe7a8", 255))
                d.ellipse([px - r * 0.3, py - r * 0.34, px + r * 0.3, py + r * 0.34], fill=_rgba("#fffdf0", 255))
                bulbs.append((x, y + (r * 1.2) / h, r * 1.05))

    art.overlay(draw_lantern_bodies, blur=0.5)

    # warm bloom around every lantern & bulb
    dots_glow = [(x, y, (r / min(W, H)) * 1.8, "#ffb354", 0.42) for (x, y, r) in bulbs]
    dots_mid = [(x, y, (r / min(W, H)) * 0.9, "#ffe3a2", 0.5) for (x, y, r) in bulbs]
    glow_dots(art, dots_glow, blur_frac=0.032, strength=0.52)
    glow_dots(art, dots_mid, blur_frac=0.012, strength=0.6)
    for (x, y, r) in main_lanterns:
        art.add_glow(x, y, r * 5.0 / W, r * 5.0 / H, "#ffb054", 0.11, 1.7)

    # wet floor light pools from the hanging lanterns
    floor_glow = [(0.21, 0.86, 0.055, "#ffbf70", 0.24), (0.27, 0.82, 0.04, "#ffc47a", 0.17), (0.79, 0.86, 0.055, "#ffbe70", 0.23), (0.70, 0.80, 0.035, "#ffc47a", 0.15), (0.52, 0.77, 0.04, "#ffd085", 0.15)]
    glow_dots(art, floor_glow, blur_frac=0.03, strength=0.8)

    # a small cat sitting on the dry patch near the end of the alley
    def draw_cat(d, w, h, layer):
        cx, by = 0.552 * w, 0.626 * h
        s = 0.048 * h
        body = _rgba("#0b0c0e")
        # tail curling on the ground
        d.arc([cx + s * 0.15, by - s * 0.42, cx + s * 1.05, by + s * 0.16], start=-20, end=145, fill=body, width=int(s * 0.18))
        # body
        d.ellipse([cx - s * 0.42, by - s * 0.95, cx + s * 0.42, by + s * 0.04], fill=body)
        # head
        d.ellipse([cx - s * 0.34, by - s * 1.38, cx + s * 0.34, by - s * 0.72], fill=body)
        # ears
        d.polygon([(cx - s * 0.32, by - s * 1.24), (cx - s * 0.26, by - s * 1.62), (cx - s * 0.06, by - s * 1.34)], fill=body)
        d.polygon([(cx + s * 0.32, by - s * 1.24), (cx + s * 0.26, by - s * 1.62), (cx + s * 0.06, by - s * 1.34)], fill=body)
        # warm rim light on the right contour
        d.arc([cx - s * 0.42, by - s * 0.95, cx + s * 0.42, by + s * 0.04], start=-55, end=60, fill=(255, 184, 102, 150), width=max(2, int(s * 0.06)))
        d.arc([cx - s * 0.34, by - s * 1.38, cx + s * 0.34, by - s * 0.72], start=-50, end=40, fill=(255, 184, 102, 140), width=max(2, int(s * 0.055)))
    art.overlay(draw_cat, blur=0.7)

    # drifting mist in the lane + faint drizzle
    art.fog_band(cy=0.60, height=0.05, col="#ffc98d", strength=0.16, seed=31)
    art.fog_band(cy=0.70, height=0.06, col="#6f9aa0", strength=0.11, seed=32)
    rng_r = np.random.default_rng(1141)
    def draw_rain(d, w, h, layer):
        for _ in range(150):
            x = rng_r.uniform(0.12, 0.92) * w
            y = rng_r.uniform(0.12, 0.92) * h
            ln = rng_r.uniform(0.02, 0.055) * h
            c = (236, 214, 186, int(rng_r.uniform(10, 34)))
            d.line([(x, y), (x - ln * 0.18, y + ln)], fill=c, width=1)
    art.overlay(draw_rain, blur=0.4)

    return art.save(os.path.join(OUT, "glow-1.webp"), quality=88,
                    preview=os.path.join(RAW, "glow-1.jpg"),
                    grain=0.018, vignette=0.44, bloom=0.25, bloom_thresh=0.72, contrast=1.07,
                    saturation=1.13, temperature=0.004, lift=(0.009, 0.009, 0.015))


# ────────────────────────────────────────────────────────────────
# 12 · 窗边一杯 (glow-2, 3:2) — seaside cafe table at sunset
# ────────────────────────────────────────────────────────────────
def scene_glow_2():
    W, H = 1500, 1000
    art = Art(W, H, seed=121)
    # ── out-of-focus sunset ocean filling the whole canvas ──
    horizon = 0.345
    sun_x = 0.30
    art.sky([(0.0, "#1b3558"), (0.13, "#375c82"), (0.24, "#9a7682"), (0.31, "#e38f64"), (horizon, "#ffc47a"), (1, "#ffc47a")],
            sun=(sun_x, 0.325), sun_col="#ff9f4a", sun_intensity=0.66)
    art.clouds(3, "#3b5378", "#ffab74", sun=(sun_x, 0.32), coverage=0.50, softness=0.13, strength=0.86,
               base=(3.2, 2.4), y_fade=(0.0, 0.35), aspect=W / H)
    draw_sun_disc(art, sun_x, 0.33, 0.036, "#fff1d0", "#ff9e48", 0.62)
    # hazy headland on the left horizon
    far = art.ridge_line(0.345, 0.03, seed=4, rough=0.5, peaks=[(0.08, 0.07, 0.16), (0.24, 0.035, 0.1)], freq=2.4)
    art.ridge(far, "#534868", "#7a6076", seed=4, light_col="#c8876f", shadow_col="#443d62", light_x=0.3,
              haze="#ffa87a", haze_amt=0.42, texture=0.12, bottom=horizon + 0.06)
    # sea
    art.water(horizon, [(0.0, "#e9a46a"), (0.07, "#44828a"), (0.26, "#195463"), (0.65, "#0d3747"), (1.0, "#072431")],
              seed=51, sun_x=sun_x, sun_col="#ffc074", glint=0.92, wave_amp=0.2, streak_base=(3.0, 20))
    # a tiny blurry sailboat
    def draw_sail(d, w, h, layer):
        bx, by = 0.405 * w, 0.38 * h
        d.polygon([(bx - 26, by), (bx + 28, by), (bx + 16, by + 10), (bx - 16, by + 10)], fill=(26, 36, 48, 230))
        d.polygon([(bx + 2, by - 58), (bx + 2, by - 8), (bx + 30, by - 8)], fill=(250, 226, 198, 220))
        d.polygon([(bx - 3, by - 46), (bx - 3, by - 10), (bx - 20, by - 10)], fill=(236, 196, 168, 200))
    art.overlay(draw_sail, blur=1.0)
    # heavy shallow-depth-of-field blur for the exterior
    art.img = art.blur(art.img, 0.016)
    # keep the window luminous but rich (never blown out)
    art.img = art.img * 0.84
    art.add_glow(sun_x, 0.325, 0.30, 0.2, "#ffbe7c", 0.12, 1.6)

    # creamy bokeh discs from sun glints on water
    bokeh = []
    rng_b = np.random.default_rng(1201)
    for i in range(22):
        x = rng_b.uniform(0.06, 0.94)
        y = rng_b.uniform(0.05, 0.5)
        r = rng_b.uniform(0.008, 0.024) * (1.0 + 0.8 * (y / 0.52))
        col = rng_b.choice(["#ffcc82", "#ffe0b0", "#ffa85e", "#bfe0d0"])
        bokeh.append((x, y, r, col, rng_b.uniform(0.14, 0.32)))
    def draw_bokeh(d, w, h, layer):
        for x, y, r, col, a in bokeh:
            px, py, rr = x * w, y * h, r * min(w, h)
            c = _rgba(col, int(a * 255))
            d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=_rgba(col, int(a * 62)))
            d.ellipse([px - rr, py - rr, px + rr, py + rr], outline=c, width=max(2, int(rr * 0.15)))
    art.overlay(draw_bokeh, blur=2.2)

    # ── window frame ──
    wood = "#2c1b12"
    wood_hi = "#6f4526"
    def draw_window_frame(d, w, h, layer):
        # frame bands: outer border & mullions
        outer = [0.035, 0.028, 0.965, 0.553]  # x0, y0, x1, y1
        t = 0.032
        # top, bottom (sill), left, right
        d.rectangle([0, 0, w, outer[1] * h], fill=_rgba("#1c110b", 255))
        d.rectangle([0, 0, outer[0] * w, outer[3] * h], fill=_rgba("#1c110b", 255))
        d.rectangle([outer[2] * w, 0, w, outer[3] * h], fill=_rgba("#1c110b", 255))
        # inner molded frame edges (warm lit wood)
        d.rectangle([outer[0] * w - 22, outer[1] * h - 20, outer[2] * w + 22, outer[1] * h], fill=_rgba("#3a2417", 255))
        d.rectangle([outer[0] * w - 22, outer[1] * h - 20, outer[0] * w, outer[3] * h], fill=_rgba("#35201a", 255))
        d.rectangle([outer[2] * w, outer[1] * h - 20, outer[2] * w + 22, outer[3] * h], fill=_rgba("#2f1c17", 255))
        # highlight lines catching sunset
        d.line([(outer[0] * w - 2, outer[1] * h - 2), (outer[2] * w + 2, outer[1] * h - 2)], fill=(255, 196, 126, 120), width=4)
        d.line([(outer[0] * w - 2, outer[1] * h - 2), (outer[0] * w - 2, outer[3] * h)], fill=(255, 190, 118, 90), width=3)
        # mullions
        mx = 0.565
        my = 0.245
        d.rectangle([mx * w - 13, outer[1] * h, mx * w + 13, outer[3] * h], fill=_rgba("#33201a", 255))
        d.line([(mx * w + 11, outer[1] * h), (mx * w + 11, outer[3] * h)], fill=(255, 190, 120, 80), width=3)
        d.rectangle([outer[0] * w, my * h - 12, outer[2] * w, my * h + 12], fill=_rgba("#2c1b16", 255))
        d.line([(outer[0] * w, my * h + 11), (outer[2] * w, my * h + 11)], fill=(255, 188, 116, 70), width=3)
        # latch on the mullion
        d.rounded_rectangle([mx * w - 8, (my + 0.11) * h, mx * w + 8, (my + 0.19) * h], radius=4, fill=(20, 12, 9, 255))
        d.rounded_rectangle([mx * w - 5, (my + 0.125) * h, mx * w + 5, (my + 0.15) * h], radius=3, fill=(212, 164, 98, 255))
        # window sill (board under window)
        d.rectangle([0, outer[3] * h, w, 0.59 * h], fill=_rgba("#4c2e1c", 255))
        d.rectangle([0, outer[3] * h, w, (outer[3] + 0.014) * h], fill=_rgba("#7a4c2b", 255))
        d.line([(0, outer[3] * h + 2), (w, outer[3] * h + 2)], fill=(255, 212, 148, 170), width=5)
        d.line([(0, 0.59 * h), (w, 0.59 * h)], fill=(12, 7, 5, 230), width=6)
    art.overlay(draw_window_frame, blur=0.6)
    # light spill across frame
    art.add_glow(0.30, 0.30, 0.42, 0.3, "#ffcf90", 0.14, 1.5)

    # ── wooden tabletop ──
    table_top = 0.59
    tm = smoothstep(table_top - 0.002, table_top + 0.002, art.Y)
    ty = np.clip((art.Y - table_top) / (1.0 - table_top), 0.0, 1.0)
    # grain noise horizontally elongated with perspective
    gn1 = art.noise(1211, 5, (3.4, 26), 0.58)
    gn2 = art.noise(1212, 4, (9, 46), 0.62)
    grain_w = (gn1 - 0.5) * 0.5 + (gn2 - 0.5) * 0.28
    base = C("#6f4528")[None, None, :] * (1.0 - ty[..., None] ** 0.8) + C("#2b1810")[None, None, :] * (ty[..., None] ** 0.8)
    base = base * (1.0 + grain_w[..., None] * 0.52)
    # warm window light pool on the table
    pool = np.exp(-((art.X - 0.36 - ty * 0.10) / (0.34 + 0.12 * ty)) ** 2) * np.exp(-((art.Y - 0.67) / 0.2) ** 2)
    base = base + (pool * 0.5)[..., None] * C("#ffbe7c")[None, None, :]
    # cool shadow side right
    base = base * (1.0 - (np.clip((art.X - 0.55) / 0.6, 0.0, 1.0) * 0.36)[..., None])
    # darken far edge under sill
    base = base * (0.72 + 0.28 * smoothstep(0.0, 0.1, ty)[..., None])
    art.img = art.img * (1.0 - tm[..., None]) + base * tm[..., None]
    # plank seams
    def draw_planks(d, w, h, layer):
        for y in (0.665, 0.762, 0.875, 0.985):
            d.line([(0, y * h), (w, (y + 0.004) * h)], fill=(10, 5, 4, 120), width=4)
            d.line([(0, y * h + 4), (w, (y + 0.004) * h + 4)], fill=(255, 194, 130, 26), width=2)
    art.overlay(draw_planks, blur=1.2)

    # ── local shadow helper ──
    def soft_shadow(fn, blur=22, alpha=130, ox=18, oy=16):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fn(d, W, H, ox, oy, alpha)
        layer = layer.filter(ImageFilter.GaussianBlur(radius=blur))
        arr = np.asarray(layer, dtype=np.float32) / 255.0
        a = arr[..., 3:4]
        art.img = art.img * (1.0 - a) + arr[..., :3] * a

    # ── notebook (open journal) bottom-left ──
    ncx, ncy, nrot = 0.305 * W, 0.825 * H, math.radians(-5.5)
    def T(cx, cy, ang):
        ca, sa = math.cos(ang), math.sin(ang)
        def f(x, y):
            return (cx + x * ca - y * sa, cy + x * sa + y * ca)
        return f
    nT = T(ncx, ncy, nrot)
    nw, nh = 560, 300

    def shadow_notebook(d, w, h, ox, oy, alpha):
        pts = [nT(-nw / 2 + ox, -nh / 2 + oy), nT(nw / 2 + ox, -nh / 2 + oy), nT(nw / 2 + ox, nh / 2 + oy), nT(-nw / 2 + ox, nh / 2 + oy)]
        d.polygon(pts, fill=(24, 12, 8, alpha))
    soft_shadow(shadow_notebook, blur=22, alpha=150)

    def draw_notebook(d, w, h, layer):
        # leather cover
        cover = [nT(-nw / 2 - 16, -nh / 2 - 12), nT(nw / 2 + 16, -nh / 2 - 12), nT(nw / 2 + 16, nh / 2 + 14), nT(-nw / 2 - 16, nh / 2 + 14)]
        d.polygon(cover, fill=_rgba("#7b4a2d"))
        d.line(cover + [cover[0]], fill=_rgba("#3a2114"), width=6, joint="curve")
        # pages (two leaves with slight page-block thickness)
        for k in range(3):
            off = 6 - k * 3
            pg = [nT(-nw / 2 - 4, -nh / 2 + off), nT(nw / 2 + 4, -nh / 2 + off), nT(nw / 2 + 4, nh / 2 + 2 + off), nT(-nw / 2 - 4, nh / 2 + 2 + off)]
            d.polygon(pg, fill=_rgba("#d9cdb6" if k < 2 else "#f5eedf"))
        pg = [nT(-nw / 2 - 4, -nh / 2), nT(nw / 2 + 4, -nh / 2), nT(nw / 2 + 4, nh / 2), nT(-nw / 2 - 4, nh / 2)]
        d.polygon(pg, fill=_rgba("#f7f0e2"))
        # page lighting: warm left page, shaded right page toward gutter
        for sgn in (-1, 1):
            half = [nT(0, -nh / 2), nT(sgn * nw / 2, -nh / 2), nT(sgn * nw / 2, nh / 2), nT(0, nh / 2)]
            d.polygon(half, fill=(255, 226, 180, 38) if sgn < 0 else (74, 44, 26, 30))
        # gutter shadow
        for k in range(6):
            xo = k * 3 - 9
            d.line([nT(xo, -nh / 2 + 6), nT(xo, nh / 2 - 6)], fill=(70, 44, 28, int(18 + k * 5)), width=4)
        # faint ruled lines on both pages
        for sgn in (-1, 1):
            for j in range(8):
                yy = -nh / 2 + 52 + j * 25
                d.line([nT(sgn * 42, yy), nT(sgn * (nw / 2 - 26), yy)], fill=(120, 96, 72, 62), width=2)
        # handwritten-like squiggle lines (abstract, no legible text) on left page
        rng_h = np.random.default_rng(1222)
        for j in range(6):
            yy = -nh / 2 + 62 + j * 25
            x0 = -nw / 2 + 34
            x1 = x0 + rng_h.uniform(150, 215)
            pts = []
            for k in range(15):
                t = k / 14
                pts.append(nT(x0 + (x1 - x0) * t, yy + 3.5 * math.sin(t * 26 + j * 1.7)))
            d.line(pts, fill=(92, 66, 52, 130), width=3, joint="curve")
        # little sketch diagram on right page: tiny framed sunset thumbnail + circle stamp
        card = [nT(58, -96), nT(226, -96), nT(226, 10), nT(58, 10)]
        d.polygon(card, fill=_rgba("#fffaf0"))
        d.line(card + [card[0]], fill=(96, 72, 54, 150), width=3, joint="curve")
        thumb = [nT(66, -88), nT(218, -88), nT(218, 2), nT(66, 2)]
        d.polygon(thumb, fill=_rgba("#e9a26a"))
        d.polygon([nT(66, -46), nT(218, -46), nT(218, 2), nT(66, 2)], fill=_rgba("#1f5e68"))
        d.ellipse([*nT(168, -62), *nT(190, -40)] if False else [min(nT(168, -62)[0], nT(190, -40)[0]), min(nT(168, -62)[1], nT(190, -40)[1]), max(nT(168, -62)[0], nT(190, -40)[0]), max(nT(168, -62)[1], nT(190, -40)[1])], fill=_rgba("#ffe3a1"))
        d.polygon([nT(66, -36), nT(112, -64), nT(152, -30), nT(186, -52), nT(218, -32), nT(218, 2), nT(66, 2)], fill=_rgba("#274a55"))
        # stamp circle bottom-right of page
        cc = nT(160, 78)
        d.ellipse([cc[0] - 30, cc[1] - 30, cc[0] + 30, cc[1] + 30], outline=(160, 68, 44, 170), width=4)
        d.ellipse([cc[0] - 21, cc[1] - 21, cc[0] + 21, cc[1] + 21], outline=(160, 68, 44, 140), width=2)
        # ribbon bookmark hanging from the spine
        rb = [nT(-5, nh / 2 - 2), nT(14, nh / 2 - 2), nT(24, nh / 2 + 96), nT(9, nh / 2 + 86), nT(-2, nh / 2 + 102)]
        d.polygon(rb, fill=_rgba("#d25732"))
        # elastic band across right edge
        d.line([nT(nw / 2 - 24, -nh / 2 - 2), nT(nw / 2 - 24, nh / 2 + 2)], fill=(48, 32, 26, 210), width=5)
        # pen lying diagonally across the right page
        p0, p1 = nT(38, 104), nT(252, 28)
        d.line([p0, p1], fill=(28, 28, 34, 255), width=16)
        d.line([(p0[0] + 1, p0[1] - 3), (p1[0] + 1, p1[1] - 3)], fill=(110, 114, 126, 140), width=3)
        # pen tip + gold clip/band
        dxp, dyp = p1[0] - p0[0], p1[1] - p0[1]
        ln_ = math.hypot(dxp, dyp)
        ux, uy = dxp / ln_, dyp / ln_
        tip = (p1[0] + ux * 22, p1[1] + uy * 22)
        d.polygon([(p1[0] - uy * 8, p1[1] + ux * 8), (p1[0] + uy * 8, p1[1] - ux * 8), tip], fill=_rgba("#d9b06c"))
        band = (p0[0] - ux * 26, p0[1] - uy * 26)
        d.line([band, (p0[0], p0[1])], fill=_rgba("#d4ad68"), width=17)
        clip0 = (p0[0] + ux * 40, p0[1] + uy * 40)
        clip1 = (p0[0] + ux * 110, p0[1] + uy * 110)
        d.line([clip0, clip1], fill=_rgba("#e3bf7c"), width=5)
        # warm page highlight along top-facing edge
        d.line([nT(-nw / 2, -nh / 2 + 2), nT(nw / 2, -nh / 2 + 2)], fill=(255, 240, 212, 175), width=4)
    art.overlay(draw_notebook, blur=0.65)

    # ── bud vase with backlit wildflowers near the window ──
    vx, vy = 0.078 * W, 0.63 * H
    def shadow_vase(d, w, h, ox, oy, alpha):
        d.ellipse([vx - 34 + ox, vy - 14 + oy, vx + 74 + ox, vy + 44 + oy], fill=(24, 12, 8, alpha))
    soft_shadow(shadow_vase, blur=16, alpha=120, ox=18, oy=14)
    def draw_vase(d, w, h, layer):
        # stems
        stems = [((vx, vy - 34), (vx - 36, vy - 120), (vx - 72, vy - 196)), ((vx, vy - 34), (vx + 8, vy - 134), (vx + 44, vy - 232)),
                 ((vx, vy - 34), (vx + 48, vy - 96), (vx + 116, vy - 150))]
        for p0, p1, p2 in stems:
            pts = [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0], (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]) for t in np.linspace(0, 1, 18)]
            d.line(pts, fill=(58, 74, 44, 235), width=5, joint="curve")
        # sage leaves
        rng_l = np.random.default_rng(1231)
        for p0, p1, p2 in stems:
            for t in (0.35, 0.55, 0.72, 0.88):
                x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0]
                y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]
                ang = rng_l.uniform(-0.9, 0.9)
                rx_, ry_ = rng_l.uniform(20, 34), rng_l.uniform(9, 14)
                lx = x + math.cos(ang) * rx_ * 0.8
                ly = y + math.sin(ang) * rx_ * 0.8 - 4
                gc = ["#6f8760", "#546e4c", "#8ca073", "#b7a36a"][int(rng_l.integers(0, 4))]
                d.ellipse([lx - rx_, ly - ry_, lx + rx_, ly + ry_], fill=_rgba(gc, 235))
                d.line([(x, y), (lx + math.cos(ang) * rx_ * 0.7, ly + math.sin(ang) * rx_ * 0.7)], fill=(42, 58, 38, 140), width=2)
        # golden dried blossoms at stem tips
        for (bx, by) in [(vx - 72, vy - 196), (vx + 44, vy - 232), (vx + 116, vy - 150)]:
            for k in range(8):
                ang = k / 8 * math.tau + 0.3
                px_ = bx + math.cos(ang) * 13
                py_ = by + math.sin(ang) * 13
                d.ellipse([px_ - 11, py_ - 9, px_ + 11, py_ + 9], fill=_rgba(["#f2c062", "#e8a94c", "#f8d88c"][k % 3], 240))
            d.ellipse([bx - 9, by - 9, bx + 9, by + 9], fill=_rgba("#a86a2c"))
        # ceramic bud vase
        body = [(vx - 18, vy - 46), (vx + 18, vy - 46), (vx + 34, vy - 10), (vx + 28, vy + 24), (vx - 28, vy + 24), (vx - 34, vy - 10)]
        d.polygon(body, fill=_rgba("#e8dfd0"))
        # shading + warm rim from window
        d.polygon([(vx + 4, vy - 46), (vx + 18, vy - 46), (vx + 34, vy - 10), (vx + 28, vy + 24), (vx + 6, vy + 24)], fill=(96, 70, 62, 78))
        d.line([(vx - 18, vy - 44), (vx - 33, vy - 10), (vx - 28, vy + 22)], fill=(255, 226, 176, 200), width=5, joint="curve")
        d.rounded_rectangle([vx - 21, vy - 54, vx + 21, vy - 44], radius=4, fill=_rgba("#f2ebde"))
        d.line([(vx - 18, vy - 52), (vx - 2, vy - 52)], fill=(255, 238, 200, 190), width=3)
    art.overlay(draw_vase, blur=0.65)
    art.add_glow(vx / W, (vy - 196) / H, 0.085, 0.075, "#ffcc80", 0.22, 1.7)

    # ── saucer + coffee cup with steam ──
    cx, cy = 0.655 * W, 0.765 * H
    def shadow_saucer(d, w, h, ox, oy, alpha):
        d.ellipse([cx - 122 + ox, cy - 48 + oy, cx + 132 + ox, cy + 76 + oy], fill=(22, 11, 7, alpha))
    soft_shadow(shadow_saucer, blur=20, alpha=160, ox=18, oy=16)
    def draw_cup(d, w, h, layer):
        # saucer
        d.ellipse([cx - 124, cy - 44, cx + 124, cy + 62], fill=_rgba("#c9b39a"))
        d.ellipse([cx - 118, cy - 50, cx + 118, cy + 52], fill=_rgba("#f2e8d8"))
        d.ellipse([cx - 78, cy - 30, cx + 78, cy + 36], fill=_rgba("#e3d4bd"))
        d.arc([cx - 118, cy - 50, cx + 118, cy + 52], start=175, end=275, fill=(255, 244, 220, 220), width=5)
        # spoon resting on saucer right
        d.line([(cx + 56, cy + 22), (cx + 132, cy + 42)], fill=(168, 136, 92, 255), width=9)
        d.ellipse([cx + 122, cy + 26, cx + 152, cy + 50], fill=_rgba("#caa262"))
        d.ellipse([cx + 128, cy + 31, cx + 146, cy + 43], fill=(255, 226, 170, 160))
        # handle
        d.arc([cx + 52, cy - 64, cx + 122, cy + 18], start=-78, end=92, fill=_rgba("#e7dac6"), width=15)
        d.arc([cx + 52, cy - 64, cx + 122, cy + 18], start=-72, end=40, fill=(255, 242, 216, 180), width=4)
        # cup body (tapered cylinder)
        top_y, bot_y = cy - 54, cy + 18
        body = [(cx - 64, top_y), (cx + 64, top_y), (cx + 48, bot_y), (cx - 48, bot_y)]
        d.polygon(body, fill=_rgba("#f3e9d8"))
        d.polygon([(cx + 14, top_y), (cx + 64, top_y), (cx + 48, bot_y), (cx + 11, bot_y)], fill=(112, 82, 64, 64))
        d.polygon([(cx + 38, top_y), (cx + 64, top_y), (cx + 48, bot_y), (cx + 30, bot_y)], fill=(72, 50, 42, 56))
        # warm rim light on left
        d.line([(cx - 63, top_y), (cx - 48, bot_y)], fill=(255, 238, 200, 210), width=5)
        # cup base shadow
        d.ellipse([cx - 42, bot_y - 8, cx + 42, bot_y + 10], fill=(120, 86, 62, 92))
        # rim ellipse
        d.ellipse([cx - 65, top_y - 17, cx + 65, top_y + 17], fill=_rgba("#fbf4e6"))
        d.ellipse([cx - 58, top_y - 12, cx + 58, top_y + 12], fill=_rgba("#5c3018"))
        # crema ring & coffee gloss reflecting window
        d.ellipse([cx - 52, top_y - 9, cx + 52, top_y + 9], fill=_rgba("#3f1f0f"))
        d.arc([cx - 54, top_y - 10, cx + 54, top_y + 10], start=180, end=360, fill=(196, 138, 82, 150), width=4)
        d.ellipse([cx - 34, top_y - 7, cx + 6, top_y + 1], fill=(255, 206, 142, 96))
        d.ellipse([cx - 16, top_y - 5, cx - 2, top_y - 1], fill=(255, 236, 204, 165))
        # steam wisps
        for k, (ox, amp, ph, top) in enumerate([(-22, 22, 0.4, 190), (4, 28, 2.1, 228), (28, 18, 4.0, 172)]):
            pts = []
            for i in range(22):
                t = i / 21
                yy = top_y - 8 - t * top
                xx = cx + ox + math.sin(t * 5.2 + ph) * amp * (0.35 + 0.65 * t) + t * 16
                pts.append((xx, yy))
            d.line(pts, fill=(255, 244, 228, int(62 - k * 8)), width=11 - k * 2, joint="curve")
    art.overlay(draw_cup, blur=0.7)
    # soft steam haze
    def draw_steam_soft(d, w, h, layer):
        for ox, yy in [(-16, cy - 140), (10, cy - 190), (26, cy - 120)]:
            d.ellipse([cx + ox - 44, yy - 60, cx + ox + 44, yy + 60], fill=(255, 240, 220, 20))
    art.overlay(draw_steam_soft, blur=26)
    art.add_glow(cx / W, (cy - 48) / H, 0.1, 0.08, "#ffd9a0", 0.14, 1.8)

    # ── vintage film camera right side ──
    camx, camy, camrot = 0.825 * W, 0.705 * H, math.radians(-8.5)
    cT = T(camx, camy, camrot)
    def shadow_cam(d, w, h, ox, oy, alpha):
        pts = [cT(-146 + ox, -78 + oy), cT(146 + ox, -78 + oy), cT(152 + ox, 84 + oy), cT(-138 + ox, 84 + oy)]
        d.polygon(pts, fill=(20, 10, 7, alpha))
    soft_shadow(shadow_cam, blur=22, alpha=165, ox=16, oy=16)
    def draw_camera(d, w, h, layer):
        # strap lugs & leather strap peeking right
        d.line([cT(130, -30), cT(210, 10), cT(252, 96)], fill=(64, 40, 26, 235), width=17, joint="curve")
        d.line([cT(-128, -30), cT(-70, -96), cT(30, -108)], fill=(56, 34, 22, 220), width=14, joint="curve")
        # main body (dark leatherette)
        body = [cT(-138, -64), cT(138, -64), cT(144, 76), cT(-132, 76)]
        d.polygon(body, fill=_rgba("#23211f"))
        # subtle leather sheen
        d.polygon([cT(-138, -64), cT(-40, -64), cT(-60, 76), cT(-132, 76)], fill=(96, 84, 74, 46))
        for yy in range(-52, 70, 14):
            d.line([cT(-132, yy), cT(140, yy)], fill=(6, 6, 6, 70), width=2)
        # brushed silver top plate
        top = [cT(-140, -82), cT(142, -82), cT(140, -58), cT(-138, -58)]
        d.polygon(top, fill=_rgba("#c7bfae"))
        d.polygon([cT(-140, -82), cT(142, -82), cT(142, -76), cT(-140, -76)], fill=(255, 244, 224, 210))
        d.line([cT(-138, -58), cT(140, -58)], fill=(40, 38, 36, 230), width=4)
        # silver bottom plate
        d.polygon([cT(-132, 68), cT(146, 68), cT(146, 84), cT(-132, 84)], fill=_rgba("#afa694"))
        d.line([cT(-132, 70), cT(146, 70)], fill=(255, 240, 214, 160), width=3)
        # prism housing
        prism = [cT(-46, -82), cT(44, -82), cT(30, -108), cT(-30, -108)]
        d.polygon(prism, fill=_rgba("#d3cbb9"))
        d.line([cT(-46, -82), cT(-30, -108), cT(30, -108), cT(44, -82)], fill=(255, 246, 228, 220), width=4, joint="curve")
        # rewind knob left
        d.ellipse([cT(-114, -102)[0] - 22, cT(-114, -102)[1] - 18, cT(-114, -102)[0] + 22, cT(-114, -102)[1] + 18], fill=_rgba("#b7ae9c"))
        d.polygon([cT(-76, -98), cT(-56, -98), cT(-56, -80), cT(-76, -80)], fill=_rgba("#cfc6b4"))
        # shutter dial right
        d.ellipse([cT(102, -100)[0] - 20, cT(102, -100)[1] - 16, cT(102, -100)[0] + 20, cT(102, -100)[1] + 16], fill=_rgba("#b2a895"))
        d.ellipse([cT(102, -104)[0] - 14, cT(102, -104)[1] - 10, cT(102, -104)[0] + 14, cT(102, -104)[1] + 10], fill=_rgba("#d8d0bf"))
        # shutter button + advance lever
        d.line([cT(124, -86), cT(170, -98)], fill=_rgba("#cfc6b4"), width=9)
        d.ellipse([cT(174, -100)[0] - 9, cT(174, -100)[1] - 9, cT(174, -100)[0] + 9, cT(174, -100)[1] + 9], fill=_rgba("#e5dcc8"))
        # viewfinder windows on top plate
        vf = [cT(-118, -76), cT(-84, -76), cT(-84, -64), cT(-118, -64)]
        d.polygon(vf, fill=_rgba("#18242c"))
        d.line([vf[0], vf[1]], fill=(255, 230, 190, 170), width=3)
        d.polygon([cT(74, -75), cT(96, -75), cT(96, -64), cT(74, -64)], fill=_rgba("#1b2731"))
        # red badge dot
        rb = cT(-112, -24)
        d.ellipse([rb[0] - 8, rb[1] - 8, rb[0] + 8, rb[1] + 8], fill=_rgba("#d64a2c"))
        # lens barrel (concentric)
        lx, ly = cT(-18, 8)
        for r, col in [(84, "#151515"), (78, "#2a2a2c"), (70, "#111112"), (62, "#3c3c40"), (54, "#1b1b1d")]:
            d.ellipse([lx - r, ly - r * 0.97, lx + r, ly + r * 0.97], fill=_rgba(col))
        # ribbed grip ticks around outer ring
        for k in range(36):
            ang = k / 36 * math.tau
            x0, y0 = lx + math.cos(ang) * 73, ly + math.sin(ang) * 70.8
            x1, y1 = lx + math.cos(ang) * 83, ly + math.sin(ang) * 80.5
            d.line([(x0, y0), (x1, y1)], fill=(96, 94, 92, 130), width=2)
        # silver lens ring
        d.ellipse([lx - 58, ly - 56, lx + 58, ly + 56], fill=_rgba("#bbb3a2"))
        d.arc([lx - 58, ly - 56, lx + 58, ly + 56], start=185, end=300, fill=(255, 244, 222, 220), width=5)
        d.ellipse([lx - 49, ly - 47, lx + 49, ly + 47], fill=_rgba("#141416"))
        # glass element with sky + sunset reflections
        d.ellipse([lx - 40, ly - 39, lx + 40, ly + 39], fill=_rgba("#152c38"))
        d.ellipse([lx - 34, ly - 33, lx + 28, ly + 30], fill=_rgba("#2a5e6c", 190))
        d.ellipse([lx - 26, ly - 22, lx + 4, ly + 16], fill=_rgba("#f0a468", 150))
        d.ellipse([lx + 6, ly - 30, lx + 32, ly - 6], fill=_rgba("#7cb8c2", 130))
        d.ellipse([lx - 14, ly - 16, lx + 8, ly + 10], fill=_rgba("#0c1820", 180))
        # specular highlights
        d.ellipse([lx - 26, ly - 26, lx - 8, ly - 12], fill=(255, 246, 228, 220))
        d.ellipse([lx + 12, ly + 14, lx + 22, ly + 24], fill=(255, 224, 176, 150))
        d.arc([lx - 40, ly - 39, lx + 40, ly + 39], start=200, end=258, fill=(255, 234, 200, 200), width=4)
    art.overlay(draw_camera, blur=0.65)

    # ── foreground soft bokeh petals & light leak ──
    stray = [(0.115, 0.865, 0.022, "#ffcf8e", 0.36), (0.155, 0.935, 0.016, "#ffe2b4", 0.3), (0.04, 0.79, 0.028, "#ffb46c", 0.3),
             (0.62, 0.925, 0.02, "#ffd596", 0.26), (0.93, 0.9, 0.026, "#ffbe7c", 0.24)]
    glow_dots(art, stray, blur_frac=0.008, strength=0.55)
    # warm anamorphic light wash from window
    art.add_glow(0.33, 0.24, 0.5, 0.34, "#ffc988", 0.07, 1.5)
    # gentle cool shadow bottom-right
    art.img = art.img * (1.0 - np.clip((art.X * 0.55 + art.Y * 0.7 - 0.80) * 0.8, 0.0, 0.38))[..., None]

    return art.save(os.path.join(OUT, "glow-2.webp"), quality=88,
                    preview=os.path.join(RAW, "glow-2.jpg"),
                    grain=0.015, vignette=0.33, bloom=0.17, bloom_thresh=0.8, contrast=1.07,
                    saturation=1.12, temperature=0.012, lift=(0.014, 0.011, 0.009), exposure=0.96)


# ────────────────────────────────────────────────────────────────
# 13 · 暮色码头 (glow-3, 3:2) — wooden pier, couple & string lights
# ────────────────────────────────────────────────────────────────
def scene_glow_3():
    W, H = 1500, 1000
    art = Art(W, H, seed=131)
    horizon = 0.555
    sun_x = 0.655

    art.sky([(0.0, "#090f29"), (0.16, "#131f45"), (0.32, "#2b2c5c"), (0.44, "#5d3e6e"),
             (0.52, "#b56377"), (horizon, "#f3a271"), (1.0, "#f3a271")],
            sun=(sun_x, horizon - 0.004), sun_col="#ffac76", sun_intensity=0.85)
    art.stars(count=240, y_max=0.42, seed=3, col="#f4efe2", brightness=0.62)
    art.clouds(4, "#2b2f5b", "#ee9a8b", sun=(sun_x, 0.54), coverage=0.58, softness=0.1, strength=0.6,
               base=(3.2, 2.6), y_fade=(0.06, horizon), aspect=W / H)
    art.clouds(8, "#3e386a", "#ffc29a", sun=(sun_x, 0.555), coverage=0.65, softness=0.06, strength=0.4,
               base=(5.2, 3.0), y_fade=(0.24, horizon), aspect=W / H)
    # post-sunset ember glow
    art.add_glow(sun_x, horizon - 0.008, 0.30, 0.10, "#ffb074", 0.42, 1.6)
    art.add_glow(sun_x, horizon - 0.002, 0.13, 0.04, "#ffd7a2", 0.5, 1.7)
    # crescent moon
    mx, my = 0.16, 0.135
    art.add_glow(mx, my, 0.13, 0.13, "#ffe8d0", 0.2, 1.6)
    def draw_moon(d, w, h, layer):
        cx, cy, r = mx * w, my * h, 0.023 * w
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(253, 242, 222, 255))
        d.ellipse([cx - r + r * 0.5, cy - r * 1.05, cx + r + r * 0.5, cy + r * 0.9], fill=(17, 28, 62, 255))
    art.overlay(draw_moon, blur=0.8)

    # distant mountain ridge
    far = art.ridge_line(0.542, 0.045, seed=4, rough=0.54, peaks=[(0.16, 0.07, 0.17), (0.42, 0.085, 0.13), (0.93, 0.06, 0.1)], freq=2.6)
    art.ridge(far, "#2a315d", "#474273", seed=4, light_col="#a86a82", shadow_col="#232b56", light_x=0.65,
              haze="#c17c86", haze_amt=0.34, texture=0.12, bottom=horizon + 0.008)

    # distant town silhouette (left-center) with warm lights
    town_dots = []
    rng_t = np.random.default_rng(1301)
    def draw_town(d, w, h, layer):
        x = 0.0
        hy = horizon * h + 4
        while x < 0.525 * w:
            hw = rng_t.uniform(0.012, 0.036) * w
            hh = rng_t.uniform(0.015, 0.062) * h * (0.68 + 0.5 * math.sin(x / w * 5.2))
            c = _rgba(["#141b3c", "#192044", "#101736"][int(rng_t.integers(0, 3))])
            d.rectangle([x, hy - hh, x + hw, hy], fill=c)
            if rng_t.random() < 0.5:
                d.polygon([(x, hy - hh), (x + hw * 0.5, hy - hh - hw * 0.55), (x + hw, hy - hh)], fill=c)
            # lit windows
            nw = int(rng_t.integers(1, 4))
            for _ in range(nw):
                wx = x + rng_t.uniform(0.12, 0.82) * hw
                wy = hy - rng_t.uniform(0.15, 0.85) * hh
                rr = rng_t.uniform(1.3, 2.6)
                d.ellipse([wx - rr, wy - rr, wx + rr, wy + rr], fill=_rgba(["#ffd388", "#ffb964", "#ffe7b3"][int(rng_t.integers(0, 3))]))
                if rng_t.random() < 0.55:
                    town_dots.append((wx / w, wy / h, rng_t.uniform(0.004, 0.011), "#ffbf6b", rng_t.uniform(0.35, 0.7)))
            x += hw * rng_t.uniform(0.72, 1.02)
        # church spire
        sx, sy = 0.205 * w, hy
        d.rectangle([sx - 9, sy - 0.085 * h, sx + 9, sy], fill=(16, 22, 48, 255))
        d.polygon([(sx - 11, sy - 0.085 * h), (sx, sy - 0.132 * h), (sx + 11, sy - 0.085 * h)], fill=(16, 22, 48, 255))
        d.ellipse([sx - 2.5, sy - 0.083 * h, sx + 2.5, sy - 0.078 * h], fill=(255, 214, 140, 255))
        # right headland
        d.polygon([(0.865 * w, hy), (0.925 * w, hy - 0.03 * h), (0.985 * w, hy - 0.045 * h), (1.02 * w, hy - 0.04 * h), (1.02 * w, hy + 2)], fill=(15, 20, 44, 255))
        # far lighthouse tip light
        d.ellipse([0.948 * w - 3, hy - 0.052 * h - 3, 0.948 * w + 3, hy - 0.052 * h + 3], fill=(255, 232, 174, 255))
        town_dots.append((0.948, hy / h - 0.052, 0.008, "#ffe0a0", 0.8))
    art.overlay(draw_town, blur=0.8)
    art.add_glow(0.24, horizon - 0.012, 0.28, 0.07, "#ffab66", 0.34, 1.6)
    glow_dots(art, town_dots, blur_frac=0.006, strength=0.85)

    # water
    art.water(horizon, [(0.0, "#e39a82"), (0.06, "#4d5d88"), (0.24, "#1e3364"), (0.6, "#101f48"), (1.0, "#07122b")],
              seed=61, sun_x=sun_x, sun_col="#ffd193", glint=0.95, wave_amp=0.13, streak_base=(3.2, 22), calm=0.18)
    water_streaks(art, horizon, seed=3, count=110, col_light="#ffd09a", col_dark="#061026", alpha_light=48, alpha_dark=66, min_len=34, max_len=210)
    # town light reflections on water
    art.add_glow(0.22, horizon + 0.04, 0.24, 0.05, "#ffb266", 0.28, 1.6)
    glow_dots(art, [(0.08, horizon + 0.035, 0.028, "#ffbd70", 0.35), (0.17, horizon + 0.05, 0.034, "#ffb86a", 0.34),
                    (0.31, horizon + 0.04, 0.03, "#ffbe72", 0.3), (0.42, horizon + 0.03, 0.022, "#ffc47a", 0.26)], blur_frac=0.018, strength=0.8)
    art.fog_band(cy=horizon + 0.006, height=0.018, col="#e59d86", strength=0.24, seed=6)

    # ── wooden pier ──
    vp = (0.515, 0.50)
    # deck quad: far edge (0.45..0.595 at y=0.668) → bottom (-0.04..0.485 at y=1.07)
    deck = [(-0.04, 1.07), (0.448, 0.668), (0.596, 0.668), (0.485, 1.07)]
    deck_mask = art.poly_mask(deck, blur_px=1.0)
    dy = np.clip((art.Y - 0.668) / (1.07 - 0.668), 0.0, 1.0)
    dc = C("#3d2d3f")[None, None, :] * (1.0 - dy[..., None]) + C("#181220")[None, None, :] * (dy[..., None] ** 0.75)
    dgn = art.noise(1311, 4, (3.4, 22), 0.58)
    dc = dc * (0.86 + 0.28 * dgn[..., None])
    # warm bounce from sky/town on far deck
    dc = dc + (np.exp(-((art.X - 0.50) / 0.16) ** 2) * (1.0 - dy) * 0.35)[..., None] * C("#d78e7c")[None, None, :]
    art.img = art.img * (1.0 - deck_mask[..., None]) + dc * deck_mask[..., None]

    # side fascia & support posts under deck
    def draw_pier_side(d, w, h, layer):
        # left side skirt
        d.polygon([(-0.04 * w, 1.07 * h), (0.448 * w, 0.668 * h), (0.448 * w, 0.692 * h), (-0.03 * w, 1.14 * h)], fill=(12, 10, 20, 235))
        # right side skirt (visible thickness)
        d.polygon([(0.596 * w, 0.668 * h), (0.485 * w, 1.07 * h), (0.498 * w, 1.145 * h), (0.598 * w, 0.70 * h)], fill=(15, 11, 22, 240))
        # support piles in the water on the right
        for t in (0.24, 0.46, 0.68, 0.90):
            x = 0.596 + (0.490 - 0.596) * t
            y = 0.668 + (1.07 - 0.668) * t
            rr = 6 + 17 * t
            d.rectangle([x * w - rr, y * h + 6, x * w + rr, y * h + rr * 3.4], fill=(9, 9, 18, 240))
            # faint reflected ripple at pile base
            d.ellipse([x * w - rr * 1.6, y * h + rr * 3.0, x * w + rr * 1.6, y * h + rr * 4.2], fill=(8, 12, 28, 120))
        # plank seams in perspective (fanning toward vp)
        nrows = 15
        for i in range(nrows):
            t = (i / nrows) ** 1.75
            y = 0.668 + (1.07 - 0.668) * t
            xl = -0.04 + (0.448 + 0.04) * t
            xr = 0.485 + (0.596 - 0.485) * t
            d.line([(xl * w, y * h), (xr * w, y * h)], fill=(6, 4, 10, int(110 + 70 * t)), width=max(2, int(2 + 5 * t)))
            # short plank end joints
            rng_j = np.random.default_rng(1320 + i)
            for k in range(2):
                u = rng_j.uniform(0.15, 0.85)
                xj = xl + (xr - xl) * u
                y2 = 0.668 + (1.07 - 0.668) * min(1.0, ((i + 1) / nrows) ** 1.75)
                d.line([(xj * w, y * h + 2), (xj * w, y2 * h)], fill=(6, 4, 10, int(80 + 50 * t)), width=max(1, int(1 + 3 * t)))

    layer_p = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_pier_side(ImageDraw.Draw(layer_p), W, H, layer_p)
    arr_p = np.asarray(layer_p, dtype=np.float32) / 255.0
    a_p = arr_p[..., 3:4]
    art.img = art.img * (1.0 - a_p) + arr_p[..., :3] * a_p

    # right railing posts & top rail along the deck edge
    rail_posts = []
    for t in (0.0, 0.17, 0.36, 0.58, 0.82):
        x = 0.596 + (0.482 - 0.596) * t
        y = 0.668 + (1.07 - 0.668) * t
        ht = 24 + 228 * (t ** 1.35)
        rail_posts.append((x * W, y * H, ht, t))
    # left lamp post near the pier end
    lp_x, lp_y = 0.452 * W, 0.674 * H
    lamp_top_y = lp_y - 190

    def draw_railing(d, w, h, layer):
        # right railing (posts + top rail)
        tops = []
        for (px, py, ht, t) in rail_posts:
            pw = max(4, int(5 + 16 * t))
            d.rectangle([px - pw, py - ht, px + pw, py + 6], fill=(11, 10, 19, 255))
            # warm rim on window side (left) of post
            d.line([(px - pw + 2, py - ht + 4), (px - pw + 2, py + 2)], fill=(255, 182, 112, 95), width=max(2, int(2 + 3 * t)))
            # cap
            d.rectangle([px - pw * 1.3, py - ht - 6, px + pw * 1.3, py - ht], fill=(16, 14, 24, 255))
            tops.append((px, py - ht))
        # top rail connecting (from far to near)
        for i in range(len(tops) - 1):
            x0, y0 = tops[i]; x1, y1 = tops[i + 1]
            t0 = rail_posts[i][3]; t1 = rail_posts[i + 1][3]
            d.line([(x0, y0 + 8), (x1, y1 + 8)], fill=(12, 10, 20, 255), width=int(5 + 9 * (t0 + t1) * 0.5))
            d.line([(x0, y0 + 4), (x1, y1 + 4)], fill=(255, 182, 110, 80), width=3)
            # mid rail
            d.line([(x0, y0 + 8 + rail_posts[i][2] * 0.5), (x1, y1 + 8 + rail_posts[i + 1][2] * 0.5)], fill=(12, 10, 20, 235), width=int(3 + 5 * (t0 + t1) * 0.5))
        # left lamp post
        d.rectangle([lp_x - 4, lamp_top_y, lp_x + 4, lp_y + 8], fill=(12, 10, 18, 255))
        d.line([(lp_x - 3, lamp_top_y + 6), (lp_x - 3, lp_y)], fill=(255, 188, 120, 100), width=2)
        # lamp head
        d.polygon([(lp_x - 16, lamp_top_y), (lp_x, lamp_top_y - 16), (lp_x + 16, lamp_top_y)], fill=(14, 12, 20, 255))
        d.rounded_rectangle([lp_x - 11, lamp_top_y, lp_x + 11, lamp_top_y + 26], radius=5, fill=_rgba("#ffcf88"))
        d.ellipse([lp_x - 6, lamp_top_y + 4, lp_x + 6, lamp_top_y + 20], fill=_rgba("#fff6dc"))
        # low bench on the left of the deck
        bx, by = 0.19 * w, 0.90 * h
        d.polygon([(bx - 118, by - 56), (bx + 24, by - 66), (bx + 30, by - 48), (bx - 112, by - 38)], fill=(13, 11, 20, 255))
        d.polygon([(bx - 104, by - 44), (bx + 26, by - 54), (bx + 32, by - 36), (bx - 98, by - 26)], fill=(17, 14, 24, 255))
        d.line([(bx - 118, by - 56), (bx + 24, by - 66)], fill=(255, 186, 118, 95), width=4)
        for lx_ in (bx - 94, bx - 44, bx + 10):
            d.rectangle([lx_, by - 36, lx_ + 9, by + 30], fill=(10, 8, 16, 255))
    art.overlay(draw_railing, blur=0.6)

    # lamp light cone + pool on deck
    art.add_glow(lp_x / W, (lamp_top_y + 10) / H, 0.075, 0.07, "#ffc77e", 0.42, 1.6)
    art.add_glow(lp_x / W, lp_y / H + 0.085, 0.13, 0.06, "#ffbe72", 0.3, 1.6)

    # ── couple silhouette on the pier, seen from behind ──
    fig_x, fig_y = 0.512 * W, 0.736 * H
    def draw_couple_shadow(d, w, h, layer):
        d.ellipse([fig_x - 66, fig_y - 10, fig_x + 70, fig_y + 22], fill=(4, 3, 8, 180))
        # soft upward streak reflection on planks
        d.polygon([(fig_x - 44, fig_y + 4), (fig_x + 48, fig_y + 4), (fig_x + 34, fig_y + 150), (fig_x - 30, fig_y + 150)], fill=(10, 8, 16, 90))
    art.overlay(draw_couple_shadow, blur=12)

    def draw_couple(d, w, h, layer):
        dark = (11, 11, 20, 255)
        # slightly taller figure (left) in a long coat
        lx = fig_x - 20
        h1 = 152
        # coat
        d.polygon([(lx - 19, fig_y - 94), (lx + 19, fig_y - 94), (lx + 30, fig_y - 24), (lx + 26, fig_y + 2), (lx - 28, fig_y + 2), (lx - 30, fig_y - 30)], fill=dark)
        # arms
        d.line([(lx + 16, fig_y - 86), (lx + 30, fig_y - 38)], fill=dark, width=13)
        d.line([(lx - 17, fig_y - 86), (lx - 24, fig_y - 40)], fill=dark, width=12)
        # legs/boots
        for sx_ in (-11, 11):
            d.rectangle([lx + sx_ - 7, fig_y - 2, lx + sx_ + 7, fig_y + 4], fill=(7, 7, 13, 255))
        # head
        d.ellipse([lx - 14, fig_y - 132, lx + 14, fig_y - 96], fill=dark)
        # beanie cap
        d.pieslice([lx - 16, fig_y - 142, lx + 16, fig_y - 108], start=180, end=360, fill=(15, 15, 26, 255))
        # warm rim light from lamp/strings on left & top
        d.line([(lx - 18, fig_y - 92), (lx - 29, fig_y - 30), (lx - 27, fig_y)], fill=(255, 184, 112, 150), width=4, joint="curve")
        d.arc([lx - 14, fig_y - 132, lx + 14, fig_y - 96], start=190, end=300, fill=(255, 206, 146, 170), width=4)
        d.line([(lx + 19, fig_y - 94), (lx + 29, fig_y - 30)], fill=(238, 150, 120, 90), width=3)

        # shorter figure (right) with flowing scarf & hair
        rx = fig_x + 24
        # dress / coat
        d.polygon([(rx - 16, fig_y - 84), (rx + 16, fig_y - 84), (rx + 30, fig_y - 16), (rx + 24, fig_y + 3), (rx - 24, fig_y + 3), (rx - 26, fig_y - 22)], fill=(13, 12, 22, 255))
        # legs
        for sx_ in (-9, 9):
            d.rectangle([rx + sx_ - 5.5, fig_y - 2, rx + sx_ + 5.5, fig_y + 4], fill=(8, 7, 14, 255))
        # neck & head leaning toward companion
        d.ellipse([rx - 15, fig_y - 120, rx + 13, fig_y - 88], fill=dark)
        # long hair flowing right in the breeze
        d.polygon([(rx - 4, fig_y - 122), (rx + 15, fig_y - 116), (rx + 30, fig_y - 92), (rx + 42, fig_y - 70), (rx + 26, fig_y - 74), (rx + 20, fig_y - 96), (rx + 2, fig_y - 100)], fill=(10, 9, 18, 255))
        # scarf tail fluttering
        d.polygon([(rx - 12, fig_y - 86), (rx + 12, fig_y - 84), (rx + 40, fig_y - 52), (rx + 52, fig_y - 46), (rx + 34, fig_y - 40), (rx + 8, fig_y - 66), (rx - 12, fig_y - 72)], fill=(118, 42, 44, 235))
        d.line([(rx + 4, fig_y - 82), (rx + 30, fig_y - 56)], fill=(255, 178, 114, 120), width=3)
        # arm linking companion
        d.line([(rx - 14, fig_y - 76), (lx + 22, fig_y - 54)], fill=dark, width=11)
        # warm/cool rim
        d.line([(rx + 16, fig_y - 84), (rx + 29, fig_y - 16), (rx + 24, fig_y + 2)], fill=(255, 178, 128, 110), width=3, joint="curve")
        d.arc([rx - 15, fig_y - 120, rx + 13, fig_y - 88], start=-60, end=60, fill=(255, 196, 146, 150), width=4)

    art.overlay(draw_couple, blur=0.65)
    # tiny warm rim bloom around couple & reflection
    art.add_glow(fig_x / W, fig_y / H - 0.06, 0.06, 0.08, "#ffc690", 0.12, 1.8)
    art.add_glow(fig_x / W, fig_y / H + 0.085, 0.05, 0.055, "#ffb97c", 0.16, 1.7)

    # ── vintage bicycle leaning on the right railing ──
    b_x, b_y, b_s = 0.612 * W, 0.803 * H, 0.108 * H
    def draw_bike_shadow(d, w, h, layer):
        d.ellipse([b_x - b_s * 1.1, b_y - 4, b_x + b_s * 1.0, b_y + 18], fill=(4, 3, 8, 150))
    art.overlay(draw_bike_shadow, blur=10)

    def draw_bike(d, w, h, layer):
        r = b_s * 0.44
        w1 = (b_x - b_s * 0.62, b_y - r)
        w2 = (b_x + b_s * 0.58, b_y - r)
        # wheels
        for (wx, wy) in (w1, w2):
            d.ellipse([wx - r, wy - r, wx + r, wy + r], outline=(12, 11, 20, 255), width=9)
            d.ellipse([wx - r * 0.86, wy - r * 0.86, wx + r * 0.86, wy + r * 0.86], outline=(72, 64, 78, 190), width=3)
            for k in range(10):
                ang = k / 10 * math.tau
                d.line([(wx, wy), (wx + math.cos(ang) * r * 0.86, wy + math.sin(ang) * r * 0.86)], fill=(110, 102, 118, 130), width=2)
            d.ellipse([wx - 8, wy - 8, wx + 8, wy + 8], fill=(18, 16, 26, 255))
        frame_c = (24, 22, 32, 255)
        # frame diamond
        bb = (b_x - b_s * 0.08, b_y - r * 0.95)   # bottom bracket
        seat = (b_x - b_s * 0.22, b_y - r * 2.25)  # seat top
        head = (b_x + b_s * 0.40, b_y - r * 2.18)  # head tube top
        fork = (b_x + b_s * 0.50, b_y - r * 0.6)
        for p0, p1 in [(w1, bb), (bb, seat), (seat, head), (head, bb), (head, fork), (fork, w2), (w1, seat)]:
            d.line([p0, p1], fill=frame_c, width=8)
        # warm rim along top tube & seat tube
        d.line([(seat[0] + 3, seat[1] + 2), (head[0] + 2, head[1] + 3)], fill=(255, 186, 122, 130), width=3)
        d.line([(w1[0] + r * 0.5, w1[1] - r * 0.82), (w1[0] + r * 0.9, w1[1] - r * 0.3)], fill=(255, 186, 122, 130), width=3)
        # saddle
        d.polygon([(seat[0] - 26, seat[1] - 14), (seat[0] + 16, seat[1] - 8), (seat[0] + 4, seat[1] + 2), (seat[0] - 24, seat[1] - 2)], fill=(30, 20, 22, 255))
        # handlebar
        d.line([head, (head[0] - 10, head[1] - 28)], fill=frame_c, width=8)
        d.line([(head[0] - 10, head[1] - 28), (head[0] - 42, head[1] - 26)], fill=(18, 18, 28, 255), width=8)
        d.line([(head[0] - 10, head[1] - 28), (head[0] + 22, head[1] - 32), (head[0] + 32, head[1] - 20)], fill=(18, 18, 28, 255), width=7)
        # front basket
        d.polygon([(head[0] + 24, head[1] - 4), (head[0] + 68, head[1] - 10), (head[0] + 58, head[1] + 26), (head[0] + 18, head[1] + 22)], outline=(30, 26, 34, 230), width=4)
        # pedals / crank
        d.line([bb, (bb[0] + 22, bb[1] + 16)], fill=frame_c, width=6)
        d.line([(bb[0] + 10, bb[1] + 16), (bb[0] + 34, bb[1] + 16)], fill=(20, 20, 28, 255), width=7)
    art.overlay(draw_bike, blur=0.6)

    # ── string lights (fairy lights) hanging along the pier ──
    bulbs = []
    rng_b = np.random.default_rng(1333)
    def draw_strings(d, w, h, layer):
        # cable 1: from top-left off-frame down in catenary to the tall foreground right post
        p_fg = (0.472 * W, 0.985 * H - 235)
        p_far = (0.596 * W, 0.668 * H - 24)
        cable_specs = [
            ((-0.03 * W, 0.20 * H), p_fg, 0.11 * H, 15, 15),
            (p_fg, p_far, 0.075 * H, 10, 10.5),
            ((0.60 * W, 0.21 * H), (1.04 * W, 0.085 * H), 0.10 * H, 10, 13),
        ]
        for (p0, p1, sag, nb, r0) in cable_specs:
            pts = []
            for i in range(61):
                t = i / 60
                x = p0[0] + (p1[0] - p0[0]) * t
                y = p0[1] + (p1[1] - p0[1]) * t + 4 * sag * t * (1 - t)
                pts.append((x, y))
            d.line(pts, fill=(8, 8, 14, 235), width=3, joint="curve")
            for k in range(nb):
                t = (k + 0.5) / nb
                x = p0[0] + (p1[0] - p0[0]) * t
                y = p0[1] + (p1[1] - p0[1]) * t + 4 * sag * t * (1 - t)
                r = r0 * (0.85 + 0.3 * math.sin(t * math.pi)) * (0.85 + 0.3 * rng_b.random())
                py = y + r * 1.9
                # socket
                d.rectangle([x - r * 0.28, y - 1, x + r * 0.28, y + r * 0.6], fill=(12, 12, 18, 255))
                # glowing bulb
                d.ellipse([x - r, py - r * 1.12, x + r, py + r * 1.12], fill=_rgba("#ffb654", 255))
                d.ellipse([x - r * 0.62, py - r * 0.68, x + r * 0.62, py + r * 0.68], fill=_rgba("#ffe7aa", 255))
                d.ellipse([x - r * 0.28, py - r * 0.32, x + r * 0.28, py + r * 0.32], fill=_rgba("#fffcf0", 255))
                bulbs.append((x / W, py / H, r, t))
    art.overlay(draw_strings, blur=0.55)

    # bulb halos + reflections on deck planks
    glow_dots(art, [(x, y, (r / min(W, H)) * 2.4, "#ffaf52", 0.5) for (x, y, r, t) in bulbs], blur_frac=0.028, strength=0.7)
    glow_dots(art, [(x, y, (r / min(W, H)) * 1.15, "#ffe29a", 0.62) for (x, y, r, t) in bulbs], blur_frac=0.012, strength=0.75)
    # reflections of bulbs & lamp on the wet planks
    floor_dots = []
    for (x, y, r, t) in bulbs:
        fy = 0.70 + (y - 0.45) * 0.62
        if 0.69 < fy < 1.05 and -0.03 < x < 0.58:
            floor_dots.append((x + 0.008, fy, (r / min(W, H)) * 2.0, "#ffb65c", 0.36))
    floor_dots.append((lp_x / W, 0.765, 0.032, "#ffbe72", 0.4))
    floor_dots.append((fig_x / W, 0.79, 0.03, "#ffb46c", 0.24))
    floor_dots.append((0.34, 0.82, 0.035, "#ffb86c", 0.22))
    # clip floor dots to deck area
    fl_layer = Image.new("RGB", (W, H), (0, 0, 0))
    df = ImageDraw.Draw(fl_layer)
    for (x, y, r, col, inten) in floor_dots:
        px, py, rr = x * W, y * H, r * min(W, H) * 2.6
        c = tuple(int(min(1.0, v * inten) * 255) for v in C(col))
        df.ellipse([px - rr * 0.5, py - rr * 1.15, px + rr * 0.5, py + rr * 1.15], fill=c)
    fl_layer = fl_layer.filter(ImageFilter.GaussianBlur(radius=16))
    fl_arr = np.asarray(fl_layer, dtype=np.float32) / 255.0
    dmask_b = art.blur(deck_mask, 0.003)[..., None]
    fl_arr = fl_arr * dmask_b
    art.img = 1.0 - (1.0 - np.clip(art.img, 0, 1)) * (1.0 - np.clip(fl_arr * 0.85, 0, 1))

    # low mist over the water & gentle sparkles
    art.fog_band(cy=horizon + 0.15, height=0.05, col="#5a6296", strength=0.12, seed=31)
    sparks = [(0.30 + i * 0.045, horizon + 0.06 + (i % 3) * 0.05, 0.006, "#ffd39c", 0.5 - i * 0.04) for i in range(11)]
    glow_dots(art, sparks, blur_frac=0.005, strength=0.7)

    return art.save(os.path.join(OUT, "glow-3.webp"), quality=88,
                    preview=os.path.join(RAW, "glow-3.jpg"),
                    grain=0.016, vignette=0.34, bloom=0.27, bloom_thresh=0.72, contrast=1.06,
                    saturation=1.12, temperature=0.004, lift=(0.010, 0.010, 0.018), exposure=1.06)


# ────────────────────────────────────────────────────────────────
# 14 · 夜路光轨 (glow-4, 16:9) — coastal night road long exposure
# ────────────────────────────────────────────────────────────────
def scene_glow_4():
    W, H = 1600, 900
    art = Art(W, H, seed=141)
    horizon = 0.545

    art.sky([(0.0, "#08122c"), (0.22, "#10224a"), (0.42, "#1a3664"), (0.52, "#274676"), (horizon, "#3f4f80"), (1.0, "#3f4f80")])
    art.stars(count=820, y_max=0.55, seed=4, col="#f6f1e6", brightness=1.18)
    art.milky_way(0.62, 0.2, 24, 0.58, 0.085, col="#9ab4e2", strength=0.32, seed=5)
    art.add_glow(0.22, 0.54, 0.32, 0.1, "#f2a25c", 0.48, 1.55)
    art.add_glow(0.24, 0.545, 0.14, 0.045, "#ffd08a", 0.36, 1.65)

    # distant mountains + far sea sliver on the right
    far = art.ridge_line(0.53, 0.05, seed=11, rough=0.56, peaks=[(0.06, 0.08, 0.12), (0.56, 0.065, 0.11), (0.80, 0.115, 0.14), (0.98, 0.09, 0.1)], freq=3.0)
    art.ridge(far, "#213c64", "#152b4c", seed=11, light_col="#546a98", shadow_col="#13264a", light_x=0.22,
              haze="#3c5688", haze_amt=0.14, texture=0.16, bottom=horizon + 0.005)
    # sea sliver right of town
    sea_m = smoothstep(0.44, 0.47, art.X) * (1.0 - smoothstep(0.64, 0.68, art.X))
    ys = np.clip((art.Y - (horizon - 0.02)) / 0.05, 0, 1)
    seac = C("#2a4f76")[None, None, :] * (1.0 - ys[..., None] * 0.5) + C("#102a4a")[None, None, :] * (ys[..., None] * 0.5)
    seac = seac + (np.exp(-((art.X - 0.555) / 0.09) ** 2) * (1.0 - ys * 0.4) * 0.58)[..., None] * C("#ffbe80")[None, None, :]
    sm = sea_m * smoothstep(horizon - 0.022, horizon - 0.017, art.Y) * (1.0 - smoothstep(horizon + 0.02, horizon + 0.03, art.Y))
    art.img = art.img * (1.0 - sm[..., None]) + seac * sm[..., None]
    # low headland right
    hr = art.ridge_line(0.548, 0.02, seed=13, rough=0.5, peaks=[(0.72, 0.045, 0.09), (0.9, 0.05, 0.08)], freq=3.2)
    art.ridge(hr, "#14294c", "#0d1c36", seed=13, light_col="#3d5582", shadow_col="#0b1830", light_x=0.22, texture=0.16, bottom=0.60)

    # town silhouette & dense light cluster
    town_dots = []
    rng_t = np.random.default_rng(1401)
    def draw_town4(d, w, h, layer):
        cx = 0.245 * w
        # low hill under town
        d.ellipse([cx - 0.2 * w, horizon * h - 0.02 * h, cx + 0.21 * w, horizon * h + 0.055 * h], fill=(13, 20, 38, 255))
        for _ in range(70):
            u = rng_t.normal(0.0, 0.085)
            x = cx + u * w
            hy = (horizon + 0.008 - 0.012 * math.exp(-((u / 0.085) ** 2))) * h
            bw = rng_t.uniform(12, 34)
            bh = rng_t.uniform(9, 26) * (0.65 + 0.6 * math.exp(-((u / 0.085) ** 2)))
            d.rectangle([x - bw / 2, hy - bh, x + bw / 2, hy + 4], fill=(11, 17, 34, 230))
            if rng_t.random() < 0.55:
                d.polygon([(x - bw / 2, hy - bh), (x, hy - bh - bw * 0.42), (x + bw / 2, hy - bh)], fill=(11, 17, 34, 230))
            for _ in range(int(rng_t.integers(1, 4))):
                lx = x + rng_t.uniform(-0.36, 0.36) * bw
                ly = hy - rng_t.uniform(0.15, 0.85) * bh
                rr = rng_t.uniform(1.4, 2.8)
                d.ellipse([lx - rr, ly - rr, lx + rr, ly + rr], fill=_rgba(["#ffd48a", "#ffb964", "#fff0c8", "#ff9d54"][int(rng_t.integers(0, 4))]))
                town_dots.append((lx / w, ly / h, rng_t.uniform(0.004, 0.012), "#ffc070", rng_t.uniform(0.4, 0.85)))
        # scattered hillside lamps
        for _ in range(46):
            x = (0.06 + rng_t.random() * 0.38) * w
            y = (horizon - 0.028 + rng_t.random() * 0.05) * h
            rr = rng_t.uniform(1.1, 2.4)
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=_rgba(["#ffd48a", "#ffb55e", "#ffe7b0"][int(rng_t.integers(0, 3))]))
            town_dots.append((x / w, y / h, rng_t.uniform(0.004, 0.01), "#ffbf6a", rng_t.uniform(0.35, 0.75)))
        # lighthouse on far right point
        lx = 0.665 * w
        ly = horizon * h - 12
        d.rectangle([lx - 3, ly - 24, lx + 3, ly], fill=(16, 24, 44, 255))
        d.ellipse([lx - 3.5, ly - 28, lx + 3.5, ly - 21], fill=(255, 240, 200, 255))
        town_dots.append((0.665, (horizon * h - 25) / h, 0.0095, "#ffe0a2", 0.9))
        # faint rotating beam right
        d.polygon([(lx, ly - 25), (w * 1.02, ly - 54), (w * 1.02, ly - 26)], fill=(255, 230, 170, 26))
        d.polygon([(lx, ly - 25), (w * 0.47, ly - 42), (w * 0.47, ly - 20)], fill=(255, 230, 170, 16))
    art.overlay(draw_town4, blur=0.8)
    art.light_layer(lambda d, w, h, layer: d.polygon([(0.665 * w, horizon * h - 37), (w * 1.02, horizon * h - 66), (w * 1.02, horizon * h - 38)], fill=(255, 226, 164, 255)) or d.polygon([(0.665 * w, horizon * h - 37), (0.47 * w, horizon * h - 48), (0.47 * w, horizon * h - 28)], fill=(255, 226, 164, 255)), blur=14, strength=0.42, mode="screen")
    glow_dots(art, town_dots, blur_frac=0.008, strength=0.95)
    glow_dots(art, [(x, y, r * 2.6, c, i * 0.55) for (x, y, r, c, i) in town_dots[::3]], blur_frac=0.02, strength=0.75)

    # ── rolling dark hills & foreground ground ──
    ground = art.ridge_line(0.605, 0.035, seed=21, rough=0.55, peaks=[(0.04, 0.05, 0.16), (0.97, 0.085, 0.15), (0.62, 0.03, 0.14)], freq=2.6)
    art.ridge(ground, "#1f3f38", "#081516", seed=21, light_col="#3f5954", shadow_col="#081518", light_x=0.24,
              texture=0.22, bottom=1.04, noise_base=(8, 6))
    # subtle warm bounce on hills near town
    art.add_glow(0.24, 0.615, 0.24, 0.055, "#ffad64", 0.22, 1.65)

    # ── winding night road ──
    def bez(p0, p1, p2, p3, n=44):
        t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        return ((1 - t) ** 3) * np.array(p0) + 3 * ((1 - t) ** 2) * t * np.array(p1) + 3 * (1 - t) * t * t * np.array(p2) + (t ** 3) * np.array(p3)

    s1 = bez((-0.07, 1.09), (0.22, 0.99), (0.70, 0.925), (0.46, 0.80), 48)
    s2 = bez((0.46, 0.80), (0.33, 0.728), (0.085, 0.735), (0.225, 0.653), 46)
    s3 = bez((0.225, 0.653), (0.30, 0.61), (0.44, 0.606), (0.335, 0.573), 36)
    road_pts = np.concatenate([s1, s2[1:], s3[1:]], axis=0)
    n = len(road_pts)

    def road_width(t):
        return 96.0 * (1.0 - t) ** 2.15 + 3.0

    w_pts = np.array([road_width(i / (n - 1)) for i in range(n)], dtype=np.float32)
    px = road_pts[:, 0] * W
    py = road_pts[:, 1] * H
    dx = np.gradient(px); dy = np.gradient(py)
    ln = np.sqrt(dx * dx + dy * dy) + 1e-6
    nx = -dy / ln; ny = dx / ln

    # road shoulders (lighter dirt verge)
    def draw_shoulder(d, w, h, layer):
        left = [(px[i] + nx[i] * (w_pts[i] + 9 + 14 * (1 - i / n)), py[i] + ny[i] * (w_pts[i] + 9 + 14 * (1 - i / n))) for i in range(n)]
        right = [(px[i] - nx[i] * (w_pts[i] + 9 + 14 * (1 - i / n)), py[i] - ny[i] * (w_pts[i] + 9 + 14 * (1 - i / n))) for i in range(n)]
        d.polygon(left + right[::-1], fill=(34, 34, 30, 150))
    art.overlay(draw_shoulder, blur=3.0)

    # asphalt
    road_with_markings(art, road_pts, road_width, surface="#1b222c", edge_col="#b9b29f", dash_col="#d2a45a",
                       edge_width=2.2, dash_every=0, shade=False)

    # subtle wet sheen on asphalt
    def draw_asphalt_sheen(d, w, h, layer):
        for i in range(4, n - 4, 3):
            t = i / n
            c = (90, 110, 130, int(16 + 22 * (1 - t)))
            d.line([(px[i], py[i]), (px[i + 3], py[i + 3])], fill=c, width=max(2, int(w_pts[i] * 0.5)))
    art.overlay(draw_asphalt_sheen, blur=6)

    # ── long-exposure light trails ──
    def trail_points(offset_frac, jitter=0.0, seed=0):
        offs = w_pts * offset_frac
        xs = px + nx * offs
        ys = py + ny * offs
        if jitter > 0:
            wob = np.sin(np.linspace(0, math.tau * 5.5, n) + seed) * jitter * w_pts * 0.16
            xs = xs + nx * wob
            ys = ys + ny * wob
        return xs, ys

    def draw_trail_ribbon(d, w, h, xs, ys, w_scale, col, alpha, taper_far=0.25):
        left, right = [], []
        for i in range(n):
            t = i / (n - 1)
            hw = max(0.5, w_pts[i] * w_scale * (taper_far + (1 - taper_far) * (1 - t) ** 1.15))
            left.append((xs[i] + nx[i] * hw, ys[i] + ny[i] * hw))
            right.append((xs[i] - nx[i] * hw, ys[i] - ny[i] * hw))
        d.polygon(left + right[::-1], fill=_rgba(col, alpha))

    # amber tail-light stream (toward camera, outer side) + white headlight stream (inner side)
    ax, ay = trail_points(0.38, jitter=0.6, seed=0.4)
    ax2, ay2 = trail_points(0.22, jitter=0.8, seed=2.1)
    wx, wy = trail_points(-0.36, jitter=0.5, seed=1.3)
    wx2, wy2 = trail_points(-0.20, jitter=0.8, seed=3.6)

    # outer glow pass (blurred, wide)
    def draw_trails_glow(d, w, h, layer):
        draw_trail_ribbon(d, w, h, ax, ay, 0.28, "#ff7a2a", 132)
        draw_trail_ribbon(d, w, h, ax2, ay2, 0.18, "#ff9a3c", 104)
        draw_trail_ribbon(d, w, h, wx, wy, 0.26, "#ffdca2", 126)
        draw_trail_ribbon(d, w, h, wx2, wy2, 0.16, "#ffe9c2", 96)
    gl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_trails_glow(ImageDraw.Draw(gl), W, H, gl)
    gl = gl.filter(ImageFilter.GaussianBlur(radius=24))
    arr = np.asarray(gl, dtype=np.float32) / 255.0
    a = arr[..., 3:4]
    scr = 1.0 - (1.0 - np.clip(art.img, 0, 1)) * (1.0 - np.clip(arr[..., :3] * a * 1.35, 0, 1))
    art.img = art.img * (1.0 - a * 0.72) + scr * (a * 0.72)

    # mid saturated pass (soft edge)
    def draw_trails_mid(d, w, h, layer):
        draw_trail_ribbon(d, w, h, ax, ay, 0.125, "#ff6a1e", 228)
        draw_trail_ribbon(d, w, h, ax2, ay2, 0.075, "#ff963c", 210)
        draw_trail_ribbon(d, w, h, wx, wy, 0.12, "#ffe4b0", 222)
        draw_trail_ribbon(d, w, h, wx2, wy2, 0.07, "#fff0d0", 204)
    art.overlay(draw_trails_mid, blur=3.2)

    # crisp bright core
    def draw_trails_core(d, w, h, layer):
        draw_trail_ribbon(d, w, h, ax, ay, 0.06, "#ffb55e", 244)
        draw_trail_ribbon(d, w, h, ax, ay, 0.024, "#fff1cf", 240)
        draw_trail_ribbon(d, w, h, ax2, ay2, 0.034, "#ffcf86", 222)
        draw_trail_ribbon(d, w, h, wx, wy, 0.06, "#fff6e2", 250)
        draw_trail_ribbon(d, w, h, wx, wy, 0.028, "#ffffff", 246)
        draw_trail_ribbon(d, w, h, wx2, wy2, 0.03, "#ffe8bc", 226)
    art.overlay(draw_trails_core, blur=0.9)

    # soft ambient light scatter along the road
    def draw_scatter(d, w, h, layer):
        for i in range(0, n - 1, 2):
            t = i / (n - 1)
            rr = w_pts[i] * 1.9
            col = (255, 170, 92, int(26 * (1 - t) ** 0.6 + 6))
            d.ellipse([px[i] - rr, py[i] - rr * 0.55, px[i] + rr, py[i] + rr * 0.55], fill=col)
    sc = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_scatter(ImageDraw.Draw(sc), W, H, sc)
    sc = sc.filter(ImageFilter.GaussianBlur(radius=30))
    arr_s = np.asarray(sc, dtype=np.float32) / 255.0
    as_ = arr_s[..., 3:4]
    scr2 = 1.0 - (1.0 - np.clip(art.img, 0, 1)) * (1.0 - np.clip(arr_s[..., :3] * as_ * 1.1, 0, 1))
    art.img = art.img * (1.0 - as_ * 0.5) + scr2 * (as_ * 0.5)

    # light trail reflections on asphalt & warm bounce on roadside
    def draw_trail_reflect(d, w, h, layer):
        for i in range(0, n - 2, 2):
            t = i / n
            ox, oy = nx[i] * w_pts[i] * 0.72, ny[i] * w_pts[i] * 0.72
            a_ = int(46 * (1 - t) ** 0.7)
            d.line([(px[i] + ox, py[i] + oy), (px[i + 2] + ox, py[i + 2] + oy)], fill=(255, 140, 60, a_), width=max(2, int(w_pts[i] * 0.12)))
            d.line([(px[i] - ox, py[i] - oy), (px[i + 2] - ox, py[i + 2] - oy)], fill=(255, 230, 190, a_), width=max(2, int(w_pts[i] * 0.12)))
    art.overlay(draw_trail_reflect, blur=5.5)

    # roadside delineator posts + a distant car silhouette with glowing lights near town
    def draw_posts(d, w, h, layer):
        for i in range(8, n - 6, 7):
            t = i / (n - 1)
            for sign in (-1, 1):
                rx = px[i] - nx[i] * sign * (w_pts[i] + 10)
                ry = py[i] - ny[i] * sign * (w_pts[i] + 10)
                ph = 6 + 26 * (1 - t)
                d.rectangle([rx - 1.5, ry - ph, rx + 1.5, ry + 2], fill=(190, 186, 172, 220))
                d.rectangle([rx - 2.2, ry - ph, rx + 2.2, ry - ph + ph * 0.28], fill=(232, 84, 48, 235))
    art.overlay(draw_posts, blur=0.5)
    # tiny car with tail lights driving ahead near the far end
    ci = int(n * 0.845)
    cxp, cyp = px[ci], py[ci]
    ctx_, cty_ = dx[ci] / ln[ci], dy[ci] / ln[ci]
    csx, csy = nx[ci], ny[ci]
    def draw_far_car(d, w, h, layer):
        def P(f, s_): return (cxp + ctx_ * f + csx * s_, cyp + cty_ * f + csy * s_)
        d.polygon([P(-9, -5), P(9, -5), P(10, 5), P(-9, 5)], fill=(18, 22, 30, 255))
        _ell2(d, P(-3, -4.2), P(4, 3.2), fill=(255, 198, 120, 200))
    art.overlay(draw_far_car, blur=0.5)
    glow_dots(art, [((cxp - csx * 4.2) / W, (cyp - csy * 4.2) / H, 0.007, "#ff4422", 1.0),
                    ((cxp + csx * 4.2) / W, (cyp + csy * 4.2) / H, 0.007, "#ff4422", 1.0),
                    (cxp / W, cyp / H, 0.024, "#ff5c2a", 0.6), (cxp / W, cyp / H, 0.05, "#ffb05a", 0.35)], blur_frac=0.009, strength=1.0)

    # foreground silhouette: wild grass & a lone tree at right edge
    rng_g = np.random.default_rng(1441)
    def draw_fg_grass(d, w, h, layer):
        for _ in range(130):
            side = rng_g.random() < 0.5
            x = (rng_g.random() * 0.32 if side else 1 - rng_g.random() * 0.3) * w
            base = 1.01 * h
            length = rng_g.uniform(0.06, 0.19) * h
            lean = rng_g.uniform(-0.04, 0.05) * w * (1 if side else -1)
            c = _rgba("#050b0c" if rng_g.random() < 0.75 else "#1c2c24", int(rng_g.uniform(150, 245)))
            d.line([(x, base), (x + lean * 0.45, base - length * 0.55), (x + lean, base - length)], fill=c, width=int(rng_g.integers(2, 6)), joint="curve")
            if rng_g.random() < 0.22:
                d.line([(x + lean * 0.7, base - length * 0.8), (x + lean + 5, base - length * 0.97)], fill=(255, 154, 84, 92), width=2)
    art.overlay(draw_fg_grass, blur=0.8)
    tree_x = 0.905 * W
    def draw_tree(d, w, h, layer):
        tx = tree_x
        by_ = 0.665 * h
        d.polygon([(tx - 12, by_), (tx + 12, by_), (tx + 6, by_ - 120), (tx - 7, by_ - 120)], fill=(5, 11, 13, 255))
        for (ox, oy, rx_, ry_) in [(-56, -132, 72, 46), (22, -156, 82, 52), (-12, -196, 64, 44), (60, -118, 56, 36), (-78, -104, 50, 32), (12, -112, 64, 36)]:
            d.ellipse([tx + ox - rx_, by_ + oy - ry_, tx + ox + rx_, by_ + oy + ry_], fill=(6, 13, 14, 255))
        # warm rim on left side from town/trails
        for (ox, oy, rx_, ry_) in [(-56, -132, 72, 46), (-12, -196, 64, 44), (-78, -104, 50, 32)]:
            d.arc([tx + ox - rx_, by_ + oy - ry_, tx + ox + rx_, by_ + oy + ry_], start=140, end=230, fill=(224, 138, 76, 92), width=4)
    art.overlay(draw_tree, blur=1.0)

    # subtle horizon haze & atmospheric bloom over town
    art.fog_band(cy=horizon + 0.005, height=0.022, col="#32477a", strength=0.2, seed=51)

    return art.save(os.path.join(OUT, "glow-4.webp"), quality=88,
                    preview=os.path.join(RAW, "glow-4.jpg"),
                    grain=0.017, vignette=0.32, bloom=0.42, bloom_thresh=0.58, contrast=1.06,
                    saturation=1.22, temperature=-0.004, lift=(0.008, 0.010, 0.020), exposure=1.24)


# ────────────────────────────────────────────────────────────────
# 15 · 把记忆摊开 (still-life, 1:1) — editorial flatlay on linen
# ────────────────────────────────────────────────────────────────
def scene_still_life():
    W, H = 1280, 1280
    art = Art(W, H, seed=151)
    M = W  # min dimension

    # ── linen fabric base ──
    art.grad([(0.0, "#e4dac5"), (0.45, "#d6c8b0"), (1.0, "#bda98c")])
    # window sunlight diagonal patch (top-left bright → bottom-right softer)
    lightp = np.exp(-(((art.X - 0.28) * 0.85 + (art.Y - 0.26)) / 0.56) ** 2)
    art.img = art.img + (lightp * 0.075)[..., None] * C("#fff0d0")[None, None, :]
    # large soft cloth folds
    folds = art.noise(1501, 3, (2.4, 2.6), 0.55)
    fn = art.noise(1502, 2, (2.2, 2.2), 0.5)
    fold_shade = (art.noise(1503, 3, (2.6, 2.2), 0.5) - 0.5) * 0.16
    # diagonal fold band
    band = np.sin((art.X * 0.9 + art.Y * 0.55) * math.tau * 1.7 + fn * 3.4)
    art.img = art.img * (1.0 + fold_shade[..., None] + (band * 0.025)[..., None])
    # woven linen threads (fine horizontal + vertical weave)
    tw_h = art.noise(1504, 4, (40, 340), 0.6)
    tw_v = art.noise(1505, 4, (340, 40), 0.6)
    weave = (tw_h - 0.5) * 0.105 + (tw_v - 0.5) * 0.085
    art.img = art.img * (1.0 + weave[..., None])
    # subtle slub streaks
    slub = art.noise(1506, 3, (6, 180), 0.55)
    art.img = art.img * (0.975 + 0.05 * slub[..., None])
    # cool ambient shading bottom-right
    art.img = art.img * (1.0 - np.clip((art.X * 0.5 + art.Y * 0.68 - 0.78) * 0.55, 0, 0.26))[..., None]

    # botanical window shadow cast across top-right (blurred branch)
    def draw_leaf_shadow(d, w, h, layer):
        pts = [(0.48 * w, -0.02 * h), (0.60 * w, 0.12 * h), (0.76 * w, 0.22 * h), (0.96 * w, 0.30 * h)]
        d.line(pts, fill=(64, 46, 30, 58), width=16, joint="curve")
        rng_s = np.random.default_rng(1511)
        for (bx, by) in pts[1:]:
            for k in range(4):
                ang = rng_s.uniform(-1.4, 0.7)
                rx_, ry_ = rng_s.uniform(46, 86), rng_s.uniform(20, 34)
                lx = bx + math.cos(ang) * 66 + rng_s.uniform(-18, 18)
                ly = by + math.sin(ang) * 66 + rng_s.uniform(-18, 18)
                d.ellipse([lx - rx_, ly - ry_, lx + rx_, ly + ry_], fill=(64, 46, 30, 48))
    art.overlay(draw_leaf_shadow, blur=16, strength=0.85)

    def soft_shadow_poly(pts, blur=18, alpha=120, ox=16, oy=14):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.polygon([(x + ox, y + oy) for x, y in pts], fill=(34, 20, 12, alpha))
        layer = layer.filter(ImageFilter.GaussianBlur(radius=blur))
        arr = np.asarray(layer, dtype=np.float32) / 255.0
        a = arr[..., 3:4]
        art.img = art.img * (1.0 - a) + arr[..., :3] * a

    def soft_shadow_ellipse(cx, cy, rx, ry, blur=16, alpha=120, ox=14, oy=12):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.ellipse([cx - rx + ox, cy - ry + oy, cx + rx + ox, cy + ry + oy], fill=(34, 20, 12, alpha))
        layer = layer.filter(ImageFilter.GaussianBlur(radius=blur))
        arr = np.asarray(layer, dtype=np.float32) / 255.0
        a = arr[..., 3:4]
        art.img = art.img * (1.0 - a) + arr[..., :3] * a

    def T(cx, cy, ang):
        ca, sa = math.cos(ang), math.sin(ang)
        return lambda x, y: (cx + x * ca - y * sa, cy + x * sa + y * ca)

    def rr(cx, cy, wd, ht, ang):
        t = T(cx, cy, ang)
        hw, hh = wd / 2, ht / 2
        return [t(-hw, -hh), t(hw, -hh), t(hw, hh), t(-hw, hh)]

    # ── 1. Open travel journal (center-left) ──
    jcx, jcy, jrot = 0.385 * M, 0.505 * M, math.radians(-7)
    jw, jh = 640, 430
    jT = T(jcx, jcy, jrot)
    soft_shadow_poly(rr(jcx, jcy, jw + 26, jh + 26, jrot), blur=26, alpha=150, ox=20, oy=18)

    def draw_journal(d, w, h, layer):
        cover = [jT(-jw / 2 - 16, -jh / 2 - 14), jT(jw / 2 + 16, -jh / 2 - 14), jT(jw / 2 + 16, jh / 2 + 16), jT(-jw / 2 - 16, jh / 2 + 16)]
        d.polygon(cover, fill=_rgba("#6a3b20"))
        d.line(cover + [cover[0]], fill=_rgba("#2f190e"), width=7, joint="curve")
        # stitching along the spine cover
        for k in range(-jh // 2 + 30, jh // 2 - 10, 20):
            p = jT(-jw / 2 - 4, k)
            d.ellipse([p[0] - 2.5, p[1] - 2.5, p[0] + 2.5, p[1] + 2.5], fill=(236, 206, 160, 190))
        # page block edge thickness
        for k in range(4):
            off = 8 - k * 2
            pg = [jT(-jw / 2 - 6, -jh / 2 + off), jT(jw / 2 + 6, -jh / 2 + off), jT(jw / 2 + 6, jh / 2 + 2 + off), jT(-jw / 2 - 6, jh / 2 + 2 + off)]
            d.polygon(pg, fill=_rgba("#d4c7b0" if k < 3 else "#f5eedf"))
        # pages
        pages = [jT(-jw / 2 - 6, -jh / 2), jT(jw / 2 + 6, -jh / 2), jT(jw / 2 + 6, jh / 2), jT(-jw / 2 - 6, jh / 2)]
        d.polygon(pages, fill=_rgba("#f7f0e1"))
        # left page warm sunlight, right page slightly cooler/shaded
        d.polygon([jT(-jw / 2 - 6, -jh / 2), jT(0, -jh / 2), jT(0, jh / 2), jT(-jw / 2 - 6, jh / 2)], fill=(255, 228, 184, 40))
        d.polygon([jT(0, -jh / 2), jT(jw / 2 + 6, -jh / 2), jT(jw / 2 + 6, jh / 2), jT(0, jh / 2)], fill=(74, 46, 28, 26))
        # gutter shading
        for k in range(8):
            xo = k * 4 - 14
            d.line([jT(xo, -jh / 2 + 8), jT(xo, jh / 2 - 8)], fill=(72, 46, 28, int(14 + k * 6)), width=5)
        d.line([jT(0, -jh / 2), jT(0, jh / 2)], fill=(90, 64, 44, 120), width=3)
        # ruled lines and abstract handwriting
        for sgn in (-1, 1):
            for j in range(11):
                yy = -jh / 2 + 74 + j * 29
                d.line([jT(sgn * 44, yy), jT(sgn * (jw / 2 - 30), yy)], fill=(126, 102, 76, 56), width=2)
        rng_h = np.random.default_rng(1521)
        for j in range(6):
            yy = -jh / 2 + 88 + j * 29
            x0 = -jw / 2 + 44
            x1 = x0 + rng_h.uniform(170, 232)
            pts = [jT(x0 + (x1 - x0) * (k / 16), yy + 3.5 * math.sin(k / 16 * 25 + j * 1.9)) for k in range(17)]
            d.line(pts, fill=(88, 64, 52, 140), width=3, joint="curve")
        for j in range(4):
            yy = -jh / 2 + 88 + j * 29
            x0 = 42
            x1 = x0 + rng_h.uniform(150, 225)
            pts = [jT(x0 + (x1 - x0) * (k / 16), yy + 3.5 * math.sin(k / 16 * 24 + j * 2.1 + 1)) for k in range(17)]
            d.line(pts, fill=(88, 64, 52, 134), width=3, joint="curve")
        # mini sunset diorama drawn on right page
        card = [jT(48, -168), jT(258, -168), jT(258, 4), jT(48, 4)]
        d.polygon(card, fill=_rgba("#fffaf0"))
        d.line(card + [card[0]], fill=(112, 84, 60, 160), width=3, joint="curve")
        tp = [jT(60, -156), jT(246, -156), jT(246, -8), jT(60, -8)]
        d.polygon(tp, fill=_rgba("#eaa36c"))
        d.polygon([jT(60, -98), jT(246, -98), jT(246, -8), jT(60, -8)], fill=_rgba("#1f5e68"))
        sun = jT(190, -118)
        d.ellipse([sun[0] - 22, sun[1] - 22, sun[0] + 22, sun[1] + 22], fill=_rgba("#ffe4a3"))
        d.polygon([jT(60, -86), jT(106, -118), jT(150, -78), jT(190, -104), jT(246, -74), jT(246, -8), jT(60, -8)], fill=_rgba("#254a58"))
        d.polygon([jT(60, -58), jT(246, -58), jT(246, -8), jT(60, -8)], fill=_rgba("#183f47", 150))
        # round postal stamp
        cc = jT(206, 96)
        d.ellipse([cc[0] - 36, cc[1] - 36, cc[0] + 36, cc[1] + 36], outline=(164, 68, 42, 180), width=5)
        d.ellipse([cc[0] - 25, cc[1] - 25, cc[0] + 25, cc[1] + 25], outline=(164, 68, 42, 150), width=2)
        d.ellipse([cc[0] - 6, cc[1] - 6, cc[0] + 6, cc[1] + 6], fill=(164, 68, 42, 160))
        # small polaroid clipped/washi-taped on the right page edge? keep ribbon & pen
        rb = [jT(-4, jh / 2 - 2), jT(18, jh / 2 - 2), jT(34, jh / 2 + 120), jT(16, jh / 2 + 108), jT(4, jh / 2 + 128)]
        d.polygon(rb, fill=_rgba("#d25832"))
        d.line([jT(4, jh / 2), jT(20, jh / 2 + 118)], fill=(255, 190, 150, 90), width=3)
        # elastic closure band
        d.line([jT(jw / 2 - 28, -jh / 2 - 2), jT(jw / 2 - 28, jh / 2 + 2)], fill=(46, 30, 24, 215), width=6)
        # fountain pen diagonal across bottom
        p0, p1 = jT(22, 132), jT(226, 82)
        d.line([p0, p1], fill=(26, 26, 32, 255), width=16)
        d.line([(p0[0], p0[1] - 4), (p1[0], p1[1] - 4)], fill=(118, 122, 134, 150), width=3)
        dxp, dyp = p1[0] - p0[0], p1[1] - p0[1]
        ln_ = math.hypot(dxp, dyp)
        ux, uy = dxp / ln_, dyp / ln_
        tip = (p1[0] + ux * 24, p1[1] + uy * 24)
        d.polygon([(p1[0] - uy * 8, p1[1] + ux * 8), (p1[0] + uy * 8, p1[1] - ux * 8), tip], fill=_rgba("#d8b06c"))
        d.line([(p0[0] - ux * 34, p0[1] - uy * 34), p0], fill=_rgba("#d4ad68"), width=17)
        d.line([(p0[0] + ux * 44, p0[1] + uy * 44), (p0[0] + ux * 118, p0[1] + uy * 118)], fill=_rgba("#e3bf7c"), width=5)
        # page highlight along top edge
        d.line([jT(-jw / 2 - 4, -jh / 2 + 3), jT(jw / 2 + 4, -jh / 2 + 3)], fill=(255, 242, 214, 185), width=4)
    art.overlay(draw_journal, blur=0.65)

    # ── 2. Instant photo prints ──
    def draw_instant(cx, cy, pw, ph, ang, kind, tape=None, seed=0):
        soft_shadow_poly(rr(cx, cy, pw, ph, ang), blur=13, alpha=125, ox=10, oy=10)
        t = T(cx, cy, ang)
        def dr(d, w, h, layer):
            card = [t(-pw / 2, -ph / 2), t(pw / 2, -ph / 2), t(pw / 2, ph / 2), t(-pw / 2, ph / 2)]
            d.polygon(card, fill=_rgba("#f6f1e6"))
            d.line(card + [card[0]], fill=(150, 136, 116, 120), width=2, joint="curve")
            ml, mt, mb = 18, 18, ph * 0.24
            iw, ih = pw - ml * 2, ph - mt - mb
            ix0, iy0 = -pw / 2 + ml, -ph / 2 + mt
            img_poly = [t(ix0, iy0), t(ix0 + iw, iy0), t(ix0 + iw, iy0 + ih), t(ix0, iy0 + ih)]
            rng_i = np.random.default_rng(seed + 77)
            if kind == 0:  # sunset sea stack
                d.polygon(img_poly, fill=_rgba("#e8a066"))
                d.polygon([t(ix0, iy0 + ih * 0.22), t(ix0 + iw, iy0 + ih * 0.22), t(ix0 + iw, iy0 + ih), t(ix0, iy0 + ih)], fill=_rgba("#c97b68"))
                sun = t(ix0 + iw * 0.5, iy0 + ih * 0.48)
                d.ellipse([sun[0] - 26, sun[1] - 26, sun[0] + 26, sun[1] + 26], fill=_rgba("#ffe6ae"))
                d.polygon([t(ix0, iy0 + ih * 0.62), t(ix0 + iw, iy0 + ih * 0.62), t(ix0 + iw, iy0 + ih), t(ix0, iy0 + ih)], fill=_rgba("#1d5662"))
                d.polygon([t(ix0 + iw * 0.58, iy0 + ih * 0.98), t(ix0 + iw * 0.66, iy0 + ih * 0.4), t(ix0 + iw * 0.75, iy0 + ih * 0.34), t(ix0 + iw * 0.84, iy0 + ih * 0.5), t(ix0 + iw * 0.9, iy0 + ih * 0.98)], fill=_rgba("#142a30"))
                d.polygon([t(ix0, iy0 + ih * 0.84), t(ix0 + iw, iy0 + ih * 0.80), t(ix0 + iw, iy0 + ih), t(ix0, iy0 + ih)], fill=_rgba("#0e1c20"))
            elif kind == 1:  # misty mountains
                d.polygon(img_poly, fill=_rgba("#d9b3a8"))
                d.polygon([t(ix0, iy0 + ih * 0.45), t(ix0 + iw, iy0 + ih * 0.45), t(ix0 + iw, iy0 + ih), t(ix0, iy0 + ih)], fill=_rgba("#e8c3a8"))
                d.polygon([t(ix0, iy0 + ih), t(ix0 + iw * 0.22, iy0 + ih * 0.42), t(ix0 + iw * 0.48, iy0 + ih * 0.68), t(ix0 + iw * 0.78, iy0 + ih * 0.32), t(ix0 + iw, iy0 + ih * 0.62), t(ix0 + iw, iy0 + ih)], fill=_rgba("#5f7296"))
                d.polygon([t(ix0 + iw * 0.06, iy0 + ih), t(ix0 + iw * 0.30, iy0 + ih * 0.58), t(ix0 + iw * 0.58, iy0 + ih * 0.84), t(ix0 + iw * 0.88, iy0 + ih * 0.56), t(ix0 + iw, iy0 + ih)], fill=_rgba("#2c4560"))
                d.polygon([t(ix0, iy0 + ih * 0.76), t(ix0 + iw, iy0 + ih * 0.76), t(ix0 + iw, iy0 + ih), t(ix0, iy0 + ih)], fill=_rgba("#1d3c50"))
            elif kind == 2:  # aurora night
                d.polygon(img_poly, fill=_rgba("#0a1734"))
                for k in range(24):
                    sx = ix0 + rng_i.uniform(0.05, 0.95) * iw
                    sy = iy0 + rng_i.uniform(0.05, 0.55) * ih
                    sp = t(sx, sy)
                    d.ellipse([sp[0] - 1.6, sp[1] - 1.6, sp[0] + 1.6, sp[1] + 1.6], fill=(255, 246, 220, 220))
                for k, (yy, col, a) in enumerate([(0.34, "#3fe6a8", 160), (0.44, "#69d8c0", 120), (0.26, "#7f7cff", 110)]):
                    pts_top = [t(ix0 + iw * u, iy0 + ih * (yy + 0.05 * math.sin(u * 6.4 + k * 1.4 + seed))) for u in np.linspace(0.02, 0.98, 22)]
                    pts_bot = [t(ix0 + iw * u, iy0 + ih * (yy + 0.16 + 0.05 * math.sin(u * 6.4 + k * 1.4 + seed))) for u in np.linspace(0.98, 0.02, 22)]
                    d.polygon(pts_top + pts_bot, fill=_rgba(col, a))
                d.polygon([t(ix0, iy0 + ih * 0.72), t(ix0 + iw * 0.3, iy0 + ih * 0.58), t(ix0 + iw * 0.62, iy0 + ih * 0.74), t(ix0 + iw * 0.86, iy0 + ih * 0.56), t(ix0 + iw, iy0 + ih * 0.68), t(ix0 + iw, iy0 + ih), t(ix0, iy0 + ih)], fill=_rgba("#061020"))
                d.polygon([t(ix0, iy0 + ih * 0.8), t(ix0 + iw, iy0 + ih * 0.8), t(ix0 + iw, iy0 + ih), t(ix0, iy0 + ih)], fill=_rgba("#0c2a3c"))
                d.polygon([t(ix0 + iw * 0.4, iy0 + ih * 0.93), t(ix0 + iw * 0.45, iy0 + ih * 0.82), t(ix0 + iw * 0.50, iy0 + ih * 0.93)], fill=_rgba("#ffb35c"))
            else:  # warm cafe / windows abstract
                d.polygon(img_poly, fill=_rgba("#3a2a2e"))
                d.polygon([t(ix0, iy0), t(ix0 + iw * 0.6, iy0), t(ix0 + iw * 0.6, iy0 + ih), t(ix0, iy0 + ih)], fill=_rgba("#ffb35e"))
                d.polygon([t(ix0 + iw * 0.1, iy0 + ih * 0.2), t(ix0 + iw * 0.46, iy0 + ih * 0.2), t(ix0 + iw * 0.46, iy0 + ih * 0.9), t(ix0 + iw * 0.1, iy0 + ih * 0.9)], fill=_rgba("#ffe1a0"))
                d.polygon([t(ix0 + iw * 0.62, iy0), t(ix0 + iw, iy0), t(ix0 + iw, iy0 + ih), t(ix0 + iw * 0.62, iy0 + ih)], fill=_rgba("#1d3b48"))
                d.ellipse([t(ix0 + iw * 0.72, iy0 + ih * 0.32)[0] - 12, t(ix0 + iw * 0.72, iy0 + ih * 0.32)[1] - 12, t(ix0 + iw * 0.72, iy0 + ih * 0.32)[0] + 12, t(ix0 + iw * 0.72, iy0 + ih * 0.32)[1] + 12], fill=_rgba("#ffd084"))
            # subtle warm sheen on print
            d.polygon([t(ix0, iy0), t(ix0 + iw * 0.55, iy0), t(ix0 + iw * 0.25, iy0 + ih), t(ix0, iy0 + ih)], fill=(255, 250, 236, 24))
            # little pencil caption line on the bottom border (abstract)
            d.line([t(-pw * 0.32, ph / 2 - mb * 0.5), t(-pw * 0.32 + 74, ph / 2 - mb * 0.5)], fill=(110, 92, 76, 160), width=4)
            d.line([t(pw * 0.18, ph / 2 - mb * 0.5), t(pw * 0.32, ph / 2 - mb * 0.5)], fill=(110, 92, 76, 120), width=3)
            if tape:
                tx, ty, tw_, th_, tang, tcol = tape
                tt = T(tx, ty, tang)
                tp = [tt(-tw_ / 2, -th_ / 2), tt(tw_ / 2, -th_ / 2), tt(tw_ / 2, th_ / 2), tt(-tw_ / 2, th_ / 2)]
                d.polygon(tp, fill=_rgba(tcol, 205))
                d.line([tt(-tw_ / 2, -th_ / 2 + 3), tt(tw_ / 2, -th_ / 2 + 3)], fill=(255, 250, 240, 80), width=2)
        art.overlay(dr, blur=0.65)

    draw_instant(0.775 * M, 0.205 * M, 238, 284, math.radians(7), kind=0, tape=(-30, -142, 122, 34, math.radians(-5), "#e9cfa8"), seed=1)
    draw_instant(0.858 * M, 0.565 * M, 226, 270, math.radians(-6), kind=1, seed=2)
    draw_instant(0.605 * M, 0.865 * M, 224, 262, math.radians(5), kind=2, tape=(20, -132, 118, 32, math.radians(6), "#d9b894"), seed=3)
    draw_instant(0.16 * M, 0.765 * M, 168, 200, math.radians(-11), kind=3, seed=4)

    # ── 3. Vintage film camera (center-right, overlapping journal corner) ──
    camx, camy, camrot = 0.72 * M, 0.665 * M, math.radians(-10)
    cT = T(camx, camy, camrot)
    soft_shadow_poly([cT(-178 + 16, -98 + 16), cT(178 + 16, -98 + 16), cT(186 + 16, 106 + 16), cT(-168 + 16, 106 + 16)], blur=24, alpha=160, ox=4, oy=4)
    def draw_cam_sl(d, w, h, layer):
        # strap
        d.line([cT(160, -34), cT(252, 14), cT(290, 128)], fill=(64, 40, 26, 235), width=20, joint="curve")
        d.line([cT(-154, -36), cT(-108, -124), cT(-20, -142)], fill=(58, 35, 23, 225), width=17, joint="curve")
        # body
        body = [cT(-168, -80), cT(168, -80), cT(178, 96), cT(-162, 96)]
        d.polygon(body, fill=_rgba("#242220"))
        d.polygon([cT(-168, -80), cT(-52, -80), cT(-70, 96), cT(-162, 96)], fill=(104, 88, 74, 42))
        for yy in range(-64, 90, 17):
            d.line([cT(-162, yy), cT(174, yy)], fill=(6, 6, 6, 70), width=2)
        # top plate
        top = [cT(-172, -104), cT(174, -104), cT(170, -76), cT(-168, -76)]
        d.polygon(top, fill=_rgba("#c9c0ae"))
        d.polygon([cT(-172, -104), cT(174, -104), cT(174, -96), cT(-172, -96)], fill=(255, 245, 224, 215))
        d.line([cT(-168, -76), cT(170, -76)], fill=(38, 36, 34, 230), width=5)
        # bottom plate
        d.polygon([cT(-162, 86), cT(178, 86), cT(182, 106), cT(-164, 106)], fill=_rgba("#b1a895"))
        d.line([cT(-162, 88), cT(178, 88)], fill=(255, 240, 214, 150), width=3)
        # prism housing
        d.polygon([cT(-58, -104), cT(56, -104), cT(38, -136), cT(-38, -136)], fill=_rgba("#d6cdbb"))
        d.line([cT(-58, -104), cT(-38, -136), cT(38, -136), cT(56, -104)], fill=(255, 247, 230, 225), width=5, joint="curve")
        # hot shoe lines
        d.polygon([cT(-28, -132), cT(28, -132), cT(28, -122), cT(-28, -122)], fill=(120, 114, 104, 255))
        # rewind knob
        rc = cT(-140, -130)
        d.ellipse([rc[0] - 28, rc[1] - 22, rc[0] + 28, rc[1] + 22], fill=_rgba("#b8ae9c"))
        d.ellipse([rc[0] - 17, rc[1] - 12, rc[0] + 17, rc[1] + 12], fill=_rgba("#d9d0be"))
        d.polygon([cT(-96, -122), cT(-72, -122), cT(-72, -100), cT(-96, -100)], fill=_rgba("#cfc6b4"))
        # shutter dial
        sd = cT(126, -126)
        d.ellipse([sd[0] - 25, sd[1] - 20, sd[0] + 25, sd[1] + 20], fill=_rgba("#b1a794"))
        d.ellipse([sd[0] - 17, sd[1] - 13, sd[0] + 17, sd[1] + 13], fill=_rgba("#d8d0bf"))
        # advance lever & button
        d.line([cT(150, -108), cT(204, -122)], fill=_rgba("#cfc6b4"), width=11)
        ab = cT(212, -124)
        d.ellipse([ab[0] - 11, ab[1] - 11, ab[0] + 11, ab[1] + 11], fill=_rgba("#e7dec9"))
        # viewfinder windows
        d.polygon([cT(-144, -98), cT(-102, -98), cT(-102, -82), cT(-144, -82)], fill=_rgba("#18242c"))
        d.line([cT(-144, -98), cT(-102, -98)], fill=(255, 230, 190, 180), width=3)
        d.polygon([cT(90, -96), cT(116, -96), cT(116, -82), cT(90, -82)], fill=_rgba("#1b2731"))
        # red badge
        rb = cT(-138, -30)
        d.ellipse([rb[0] - 10, rb[1] - 10, rb[0] + 10, rb[1] + 10], fill=_rgba("#d64a2c"))
        # lens
        lx, ly = cT(-20, 10)
        for r, col in [(102, "#151515"), (95, "#2c2c2e"), (86, "#111112"), (76, "#3d3d41"), (66, "#1a1a1c")]:
            d.ellipse([lx - r, ly - r * 0.97, lx + r, ly + r * 0.97], fill=_rgba(col))
        for k in range(40):
            ang = k / 40 * math.tau
            d.line([(lx + math.cos(ang) * 89, ly + math.sin(ang) * 86), (lx + math.cos(ang) * 101, ly + math.sin(ang) * 98)], fill=(98, 96, 94, 130), width=2)
        d.ellipse([lx - 72, ly - 70, lx + 72, ly + 70], fill=_rgba("#bcb3a2"))
        d.arc([lx - 72, ly - 70, lx + 72, ly + 70], start=185, end=300, fill=(255, 245, 222, 220), width=6)
        d.ellipse([lx - 60, ly - 58, lx + 60, ly + 58], fill=_rgba("#141416"))
        d.ellipse([lx - 49, ly - 48, lx + 49, ly + 48], fill=_rgba("#15303c"))
        d.ellipse([lx - 42, ly - 40, lx + 34, ly + 36], fill=_rgba("#2c626f", 190))
        d.ellipse([lx - 32, ly - 28, lx + 5, ly + 18], fill=_rgba("#f0a56a", 150))
        d.ellipse([lx + 8, ly - 36, lx + 40, ly - 8], fill=_rgba("#82bcc4", 130))
        d.ellipse([lx - 17, ly - 20, lx + 10, ly + 12], fill=_rgba("#0c1920", 180))
        d.ellipse([lx - 32, ly - 32, lx - 10, ly - 15], fill=(255, 247, 230, 225))
        d.ellipse([lx + 15, ly + 18, lx + 27, ly + 30], fill=(255, 224, 176, 150))
        d.arc([lx - 49, ly - 48, lx + 49, ly + 48], start=200, end=258, fill=(255, 234, 200, 205), width=5)
    art.overlay(draw_cam_sl, blur=0.65)

    # ── 4. Ceramic coffee cup & saucer (top-left) ──
    cpx, cpy = 0.205 * M, 0.185 * M
    soft_shadow_ellipse(cpx, cpy, 150, 150, blur=22, alpha=150, ox=16, oy=14)
    def draw_cup_top(d, w, h, layer):
        # saucer
        d.ellipse([cpx - 152, cpy - 152, cpx + 152, cpy + 152], fill=_rgba("#cbb59b"))
        d.ellipse([cpx - 148, cpy - 150, cpx + 148, cpy + 148], fill=_rgba("#f3e9d9"))
        d.ellipse([cpx - 98, cpy - 98, cpx + 98, cpy + 98], fill=_rgba("#e4d6c0"))
        d.arc([cpx - 148, cpy - 150, cpx + 148, cpy + 148], start=170, end=280, fill=(255, 246, 226, 230), width=6)
        # spoon on saucer lower-right
        d.line([(cpx + 86, cpy + 84), (cpx + 152, cpy + 128)], fill=(170, 138, 94, 255), width=10)
        d.ellipse([cpx + 132, cpy + 102, cpx + 174, cpy + 140], fill=_rgba("#cca567"))
        d.ellipse([cpx + 141, cpy + 110, cpx + 164, cpy + 130], fill=(255, 230, 178, 160))
        # cup handle pointing down-right
        d.arc([cpx + 56, cpy + 20, cpx + 140, cpy + 112], start=-10, end=140, fill=_rgba("#e4d6c0"), width=18)
        d.arc([cpx + 56, cpy + 20, cpx + 140, cpy + 112], start=20, end=120, fill=(255, 244, 220, 180), width=5)
        # cup body (top-down circle with rim thickness)
        d.ellipse([cpx - 82, cpy - 80, cpx + 86, cpy + 84], fill=(110, 80, 60, 70))
        d.ellipse([cpx - 86, cpy - 86, cpx + 86, cpy + 86], fill=_rgba("#f6eddc"))
        d.arc([cpx - 86, cpy - 86, cpx + 86, cpy + 86], start=180, end=290, fill=(255, 246, 228, 220), width=6)
        # coffee
        d.ellipse([cpx - 72, cpy - 72, cpx + 72, cpy + 72], fill=_rgba("#5e3118"))
        d.ellipse([cpx - 64, cpy - 64, cpx + 64, cpy + 64], fill=_rgba("#3d1e0e"))
        d.arc([cpx - 66, cpy - 66, cpx + 66, cpy + 66], start=180, end=360, fill=(198, 140, 84, 170), width=6)
        # glossy window reflection streak across coffee
        d.pieslice([cpx - 56, cpy - 56, cpx + 56, cpy + 56], start=200, end=250, fill=(255, 208, 148, 110))
        d.polygon([(cpx - 48, cpy - 16), (cpx - 8, cpy - 54), (cpx + 6, cpy - 46), (cpx - 34, cpy - 8)], fill=(255, 236, 204, 105))
        d.ellipse([cpx - 34, cpy - 44, cpx - 14, cpy - 28], fill=(255, 244, 224, 88))
        # tiny coffee beans & sugar cubes beside saucer
        for (bx, by, ba) in [(cpx + 148, cpy - 84, 0.5), (cpx + 174, cpy - 58, 1.4), (cpx + 128, cpy - 118, 2.2)]:
            d.ellipse([bx - 13, by - 9, bx + 13, by + 9], fill=_rgba("#3b1f11"))
            t_ = T(bx, by, ba)
            d.line([t_(-10, 0), t_(10, 0)], fill=(116, 74, 48, 200), width=3)
    art.overlay(draw_cup_top, blur=0.65)
    # steam curls from the cup (faint)
    def draw_steam(d, w, h, layer):
        for k, (ox, amp, ph) in enumerate([(-16, 26, 0.4), (16, 32, 2.0), (0, 22, 3.6)]):
            pts = [(cpx + ox + math.sin(t * 5.2 + ph) * amp * (0.3 + 0.7 * t) + t * 26, cpy - 20 - t * 190) for t in np.linspace(0, 1, 20)]
            d.line(pts, fill=(255, 250, 240, 54 - k * 8), width=14, joint="curve")
    art.overlay(draw_steam, blur=14)

    # ── 5. Shells & pebbles (bottom-left) ──
    shx, shy = 0.145 * M, 0.875 * M
    soft_shadow_ellipse(shx, shy, 108, 92, blur=16, alpha=125, ox=12, oy=12)
    def draw_shells(d, w, h, layer):
        # scallop fan
        cx, cy = shx, shy
        ang0 = math.radians(-128)
        pts = [(cx, cy + 52)]
        for k in range(19):
            u = k / 18
            a = ang0 + u * math.radians(256)
            r = (94 + 8 * math.cos(u * math.tau * 8)) * (0.86 + 0.14 * math.sin(u * math.pi))
            pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
        d.polygon(pts, fill=_rgba("#eedfc8"))
        # ribs
        for k in range(17):
            u = k / 16
            a = ang0 + math.radians(14) + u * math.radians(228)
            r = 94 * (0.86 + 0.14 * math.sin((u * 0.92 + 0.04) * math.pi))
            c_ = _rgba("#d9b693", 190) if k % 2 else _rgba("#fff4e2", 200)
            d.line([(cx, cy + 48), (cx + math.cos(a) * r, cy + math.sin(a) * r)], fill=c_, width=5)
        # hinge
        d.polygon([(cx - 20, cy + 44), (cx + 20, cy + 44), (cx + 12, cy + 66), (cx - 12, cy + 66)], fill=_rgba("#cdb08d"))
        # pink tint wash on one side
        d.pieslice([cx - 92, cy - 92, cx + 92, cy + 92], start=120, end=200, fill=(226, 146, 124, 42))
        # spiral shell
        sx_, sy_ = shx + 128, shy - 46
        for k in range(6):
            rr_ = 46 - k * 7
            col = ["#e8d3b6", "#d8b998", "#f2e2cb", "#c9a684", "#ead8be", "#f6ead8"][k]
            d.ellipse([sx_ - rr_ - k * 3, sy_ - rr_ * 0.86, sx_ + rr_ - k * 3, sy_ + rr_ * 0.86], fill=_rgba(col))
        d.arc([sx_ - 54, sy_ - 46, sx_ + 44, sy_ + 46], start=200, end=330, fill=(255, 246, 228, 180), width=5)
        # pebbles
        for (px_, py_, rx_, ry_, col) in [(shx - 98, shy + 58, 24, 17, "#b6b0a1"), (shx - 62, shy + 84, 15, 11, "#9aa19f"), (shx + 20, shy + 104, 18, 12, "#c7b9a2")]:
            d.ellipse([px_ - rx_, py_ - ry_, px_ + rx_, py_ + ry_], fill=_rgba(col))
            d.arc([px_ - rx_, py_ - ry_, px_ + rx_, py_ + ry_], start=190, end=280, fill=(255, 246, 228, 170), width=3)
    art.overlay(draw_shells, blur=0.65)

    # ── 6. Brass pocket compass (bottom-center) ──
    ccx, ccy = 0.395 * M, 0.88 * M
    soft_shadow_ellipse(ccx, ccy, 62, 62, blur=12, alpha=120, ox=10, oy=10)
    def draw_compass(d, w, h, layer):
        d.ellipse([ccx - 64, ccy - 64, ccx + 64, ccy + 64], fill=_rgba("#b08a48"))
        d.ellipse([ccx - 58, ccy - 58, ccx + 58, ccy + 58], fill=_rgba("#d6b470"))
        d.arc([ccx - 64, ccy - 64, ccx + 64, ccy + 64], start=190, end=300, fill=(255, 244, 208, 220), width=5)
        d.ellipse([ccx - 46, ccy - 46, ccx + 46, ccy + 46], fill=_rgba("#f2e8d2"))
        for k in range(12):
            a = k / 12 * math.tau
            d.line([(ccx + math.cos(a) * 36, ccy + math.sin(a) * 36), (ccx + math.cos(a) * 44, ccy + math.sin(a) * 44)], fill=(96, 76, 48, 200), width=2)
        d.polygon([(ccx + 26, ccy - 24), (ccx + 4, ccy - 4), (ccx - 4, ccy + 4)], fill=_rgba("#c94d2f"))
        d.polygon([(ccx - 26, ccy + 24), (ccx - 4, ccy + 4), (ccx + 4, ccy - 4)], fill=_rgba("#3d4a58"))
        d.ellipse([ccx - 6, ccy - 6, ccx + 6, ccy + 6], fill=_rgba("#c9a45c"))
        d.ellipse([ccx - 2, ccy - 2, ccx + 2, ccy + 2], fill=(40, 32, 24, 255))
        # glass highlight
        d.arc([ccx - 42, ccy - 42, ccx + 42, ccy + 42], start=200, end=255, fill=(255, 250, 236, 170), width=5)
        # ring loop
        d.arc([ccx - 14, ccy - 86, ccx + 14, ccy - 58], start=180, end=360, fill=_rgba("#c9a45c"), width=6)
    art.overlay(draw_compass, blur=0.65)

    # ── 7. Dried flowers & eucalyptus sprigs (right side, crossing bottom corner) ──
    def draw_sprigs(d, w, h, layer):
        rng_s = np.random.default_rng(1531)
        # top-right olive sprig coming in from the edge
        branch1 = [(1.02 * w, 0.06 * h), (0.90 * w, 0.12 * h), (0.78 * w, 0.15 * h), (0.69 * w, 0.115 * h)]
        d.line(branch1, fill=(86, 96, 66, 235), width=6, joint="curve")
        for (bx, by) in branch1[1:]:
            for k in range(3):
                ang = rng_s.uniform(-1.2, 1.2)
                side = 1 if k % 2 else -1
                lx = bx + math.cos(ang) * 30
                ly = by + side * 26 + math.sin(ang) * 14
                rx_, ry_ = 34, 13
                t_ = T(lx, ly, ang + side * 0.6)
                pts = [t_(-rx_, 0), t_(-rx_ * 0.3, -ry_), t_(rx_ * 0.42, -ry_ * 0.9), t_(rx_, 0), t_(rx_ * 0.42, ry_ * 0.9), t_(-rx_ * 0.3, ry_)]
                d.polygon(pts, fill=_rgba(["#7a8a66", "#5f7355", "#94a27c", "#b0a478"][int(rng_s.integers(0, 4))], 242))
                d.line([t_(-rx_ * 0.8, 0), t_(rx_ * 0.8, 0)], fill=(54, 68, 46, 150), width=2)
        # bottom-right dried golden blooms
        branch2 = [(0.98 * w, 0.99 * h), (0.90 * w, 0.90 * h), (0.84 * w, 0.80 * h), (0.81 * w, 0.70 * h)]
        d.line(branch2, fill=(98, 92, 60, 235), width=6, joint="curve")
        for (bx, by) in [branch2[1], branch2[2]]:
            for k in range(2):
                ang = rng_s.uniform(-0.9, 0.4)
                lx = bx + math.cos(ang) * 32
                ly = by + math.sin(ang) * 26 - 6
                t_ = T(lx, ly, ang)
                pts = [t_(-30, 0), t_(0, -12), t_(30, 0), t_(0, 12)]
                d.polygon(pts, fill=_rgba("#b9a06a" if k % 2 else "#8f9a72", 240))
        tipx, tipy = 0.802 * w, 0.688 * h
        for k in range(11):
            ang = k / 11 * math.tau + 0.4
            px_ = tipx + math.cos(ang) * 22
            py_ = tipy + math.sin(ang) * 22
            d.ellipse([px_ - 17, py_ - 13, px_ + 17, py_ + 13], fill=_rgba(["#e9b658", "#d99d42", "#f4d083", "#c98a38"][k % 4], 242))
        d.ellipse([tipx - 14, tipy - 14, tipx + 14, tipy + 14], fill=_rgba("#9c6a32"))
        # small loose petals on the linen
        for _ in range(7):
            px_, py_ = rng_s.uniform(0.58, 0.9) * w, rng_s.uniform(0.62, 0.86) * h
            rr_ = rng_s.uniform(6, 11)
            d.ellipse([px_ - rr_, py_ - rr_ * 0.6, px_ + rr_, py_ + rr_ * 0.6], fill=_rgba("#d8a04c", 190))
    art.overlay(draw_sprigs, blur=0.65)

    # ── 8. Scattered ephemera: torn paper scrap & postcard stamps ──
    def draw_ephemera(d, w, h, layer):
        # small cream tag top-center-left
        t = T(0.52 * w, 0.135 * h, math.radians(-14))
        tag = [t(-64, -32), t(64, -32), t(64, 32), t(-64, 32)]
        d.polygon(tag, fill=_rgba("#f7efe0"))
        d.line(tag + [tag[0]], fill=(150, 130, 104, 140), width=2, joint="curve")
        _ell2(d, t(-48, -6), t(-36, 6), fill=_rgba("#d8cdb8"))
        _ell2(d, t(-47, -5), t(-37, 5), fill=_rgba("#c8bca6"))
        for k in range(3):
            d.line([t(-22, -12 + k * 11), t(46 - k * 8, -12 + k * 11)], fill=(104, 86, 68, 130), width=3)
        # terracotta sticker seal near camera
        sx_, sy_ = 0.605 * w, 0.36 * h
        d.ellipse([sx_ - 28, sy_ - 28, sx_ + 28, sy_ + 28], fill=_rgba("#c75530"))
        d.ellipse([sx_ - 20, sy_ - 20, sx_ + 20, sy_ + 20], outline=(255, 224, 194, 150), width=3)
        d.ellipse([sx_ - 6, sy_ - 6, sx_ + 6, sy_ + 6], fill=(255, 226, 196, 210))
    soft_shadow_poly(rr(0.52 * M, 0.135 * M, 128, 64, math.radians(-14)), blur=8, alpha=95, ox=6, oy=6)
    art.overlay(draw_ephemera, blur=0.6)

    # ── final atmospheric lighting: sunlit top-left, calm shadow bottom-right ──
    art.add_glow(0.18, 0.14, 0.62, 0.52, "#ffe0ae", 0.06, 1.5)
    art.add_glow(0.89, 0.07, 0.25, 0.18, "#e3a56f", 0.07, 1.55)

    return art.save(os.path.join(OUT, "still-life.webp"), quality=88,
                    preview=os.path.join(RAW, "still-life.jpg"),
                    grain=0.014, vignette=0.3, bloom=0.1, bloom_thresh=0.88, contrast=1.07,
                    saturation=1.08, temperature=0.01, lift=(0.012, 0.010, 0.008), exposure=0.94)


SCENES = {
    "hero-main": scene_hero_main,
    "hero-wide": scene_hero_wide,
    "coast-1": scene_coast_1,
    "coast-2": scene_coast_2,
    "coast-3": scene_coast_3,
    "coast-4": scene_coast_4,
    "wild-1": scene_wild_1,
    "wild-2": scene_wild_2,
    "wild-3": scene_wild_3,
    "wild-4": scene_wild_4,
    "glow-1": scene_glow_1,
    "glow-2": scene_glow_2,
    "glow-3": scene_glow_3,
    "glow-4": scene_glow_4,
    "still-life": scene_still_life,
}


def main():
    wanted = sys.argv[1:] or list(SCENES.keys())
    for name in wanted:
        if name not in SCENES:
            print(f"  ! unknown scene: {name}")
            continue
        print(f"→ painting {name} ...", flush=True)
        SCENES[name]()
    print("done:", ", ".join(wanted))


if __name__ == "__main__":
    main()
