"""Small procedural matte-painting toolkit used to render the album's artwork.

Everything is drawn locally with NumPy + Pillow (gradients, fractal noise,
atmospheric ridges, water reflections, aurora curtains, lights and film grain)
so the album ships with cohesive, original imagery and has no external deps.
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def C(c):
    """Convert '#rrggbb' / tuple to float RGB array."""
    if isinstance(c, str):
        c = c.lstrip("#")
        return np.array([int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)
    return np.array(c, dtype=np.float32)


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mixc(c1, c2, t):
    return C(c1) * (1.0 - t) + C(c2) * t


class Art:
    def __init__(self, w: int, h: int, seed: int = 1):
        self.w = w
        self.h = h
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.X = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        self.Y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        self.img = np.zeros((h, w, 3), dtype=np.float32)

    # ───────────────────────── noise & blur ─────────────────────────
    def noise(self, seed=0, octaves=5, base=(4, 3), persistence=0.55, ridged=False):
        rng = np.random.default_rng(self.seed * 1009 + int(seed) * 97 + 13)
        total = np.zeros((self.h, self.w), dtype=np.float32)
        amp = 1.0
        norm = 0.0
        gx, gy = base
        for _ in range(octaves):
            g = rng.random((max(2, int(round(gy))), max(2, int(round(gx))))).astype(np.float32)
            im = Image.fromarray(g, mode="F").resize((self.w, self.h), Image.Resampling.BICUBIC)
            n = np.asarray(im, dtype=np.float32)
            if ridged:
                n = 1.0 - np.abs(n * 2.0 - 1.0)
            total += n * amp
            norm += amp
            amp *= persistence
            gx *= 2
            gy *= 2
        total /= norm
        mn, mx = float(total.min()), float(total.max())
        return (total - mn) / (mx - mn + 1e-6)

    def noise1d(self, seed=0, octaves=4, base=3, persistence=0.55, n=None):
        n = n or self.w
        rng = np.random.default_rng(self.seed * 7919 + int(seed) * 53 + 7)
        xs = np.linspace(0.0, 1.0, n, dtype=np.float32)
        total = np.zeros(n, dtype=np.float32)
        amp = 1.0
        norm = 0.0
        f = max(1, int(round(base)))
        for _ in range(octaves):
            pts = rng.normal(0.0, 1.0, size=f + 2).astype(np.float32)
            xi = xs * f
            i0 = np.floor(xi).astype(int)
            fr = xi - i0
            fr = fr * fr * (3.0 - 2.0 * fr)
            v = pts[i0] * (1.0 - fr) + pts[i0 + 1] * fr
            total += amp * v
            norm += amp
            amp *= persistence
            f *= 2
        total /= norm
        return total

    def blur(self, arr, radius_frac):
        r = max(0.4, float(radius_frac) * min(self.w, self.h))
        arr = arr.astype(np.float32)
        mn = float(arr.min())
        mx = float(arr.max())
        span = mx - mn
        if span < 1e-6:
            return arr.copy()
        norm = np.clip((arr - mn) / span, 0.0, 1.0)
        if norm.ndim == 2:
            im = Image.fromarray((norm * 255.0 + 0.5).astype(np.uint8), "L")
            im = im.filter(ImageFilter.GaussianBlur(radius=r))
            out = np.asarray(im, dtype=np.float32) / 255.0
        else:
            # blur luminance + chroma encoded in RGB; scale uniformly to keep relative brightness
            im = Image.fromarray((norm * 255.0 + 0.5).astype(np.uint8), "RGB")
            im = im.filter(ImageFilter.GaussianBlur(radius=r))
            out = np.asarray(im, dtype=np.float32) / 255.0
        return out * span + mn

    # ───────────────────────── compositing ─────────────────────────
    def fill(self, c):
        self.img[:] = C(c)

    def grad(self, stops, y0=0.0, y1=1.0, blend=1.0):
        ys = np.linspace(y0, y1, self.h, dtype=np.float32)
        pos = np.array([s[0] for s in stops], dtype=np.float32)
        cols = np.stack([C(s[1]) for s in stops])
        row = np.stack([np.interp(ys, pos, cols[:, c]) for c in range(3)], axis=-1).astype(np.float32)
        arr = np.repeat(row[:, None, :], self.w, axis=1)
        if blend >= 1.0:
            self.img[:] = arr
        else:
            self.img = self.img * (1 - blend) + arr * blend

    def over(self, c, alpha):
        col = C(c) if not (isinstance(c, np.ndarray) and c.ndim == 3) else c
        a = np.clip(alpha, 0.0, 1.0)
        if a.ndim == 2:
            a = a[..., None]
        self.img = self.img * (1.0 - a) + col * a

    def screen(self, layer, strength=1.0):
        l = np.clip(layer * strength, 0.0, 1.0)
        self.img = 1.0 - (1.0 - np.clip(self.img, 0.0, 1.0)) * (1.0 - l)

    def add(self, layer, strength=1.0):
        self.img = self.img + layer * strength

    def add_glow(self, cx, cy, rx, ry, col, intensity=0.5, power=1.0):
        d = ((self.X - cx) / rx) ** 2 + ((self.Y - cy) / ry) ** 2
        g = np.exp(-d * power) * intensity
        self.img = self.img + g[..., None] * C(col)

    def multiply_mask(self, factor, alpha):
        a = np.clip(alpha, 0.0, 1.0)[..., None]
        self.img = self.img * (1.0 - a + a * factor)

    # ───────────────────────── overlays with Pillow ─────────────────────────
    def overlay(self, draw_fn, blur=0.0, mode="over", strength=1.0):
        layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        draw_fn(d, self.w, self.h, layer)
        if blur > 0:
            layer = layer.filter(ImageFilter.GaussianBlur(blur))
        arr = np.asarray(layer, dtype=np.float32) / 255.0
        rgb = arr[..., :3]
        a = arr[..., 3:4] * strength
        if mode == "over":
            self.img = self.img * (1.0 - a) + rgb * a
        elif mode == "add":
            self.img = self.img + rgb * a * 1.8
        elif mode == "screen":
            self.img = 1.0 - (1.0 - np.clip(self.img, 0.0, 1.0)) * (1.0 - np.clip(rgb * a, 0.0, 1.0))

    def light_layer(self, draw_fn, blur=0.0, strength=1.0, mode="screen"):
        layer = Image.new("RGB", (self.w, self.h), (0, 0, 0))
        d = ImageDraw.Draw(layer)
        draw_fn(d, self.w, self.h, layer)
        if blur > 0:
            layer = layer.filter(ImageFilter.GaussianBlur(blur))
        arr = np.asarray(layer, dtype=np.float32) / 255.0
        if mode == "add":
            self.img = self.img + arr * strength
        else:
            self.img = 1.0 - (1.0 - np.clip(self.img, 0.0, 1.0)) * (1.0 - np.clip(arr * strength, 0.0, 1.0))

    # ───────────────────────── atmosphere ─────────────────────────
    def sky(self, stops, sun=None, sun_col="#ffd28a", sun_intensity=1.0):
        self.grad(stops)
        if sun is not None:
            sx, sy = sun
            # wide atmospheric warmth (kept gentle so the sky stays rich, not white)
            self.add_glow(sx, sy, 0.46, 0.44, sun_col, 0.14 * sun_intensity, 1.6)
            self.add_glow(sx, sy, 0.19, 0.18, sun_col, 0.30 * sun_intensity, 1.6)
            self.add_glow(sx, sy, 0.08, 0.08, sun_col, 0.42 * sun_intensity, 1.8)
            self.add_glow(sx, sy, 0.035, 0.035, "#fff3d4", 0.75 * sun_intensity, 1.4)

    def clouds(self, seed, shadow_col, light_col, sun=(-1, 0.5), coverage=0.55, softness=0.14,
               strength=0.85, base=(4, 2.3), y_fade=(0.0, 0.95), aspect=1.0, detail=5, bottom_shade=0.28):
        n = self.noise(seed, detail, base, 0.56)
        # slight horizontal smear
        n2 = self.noise(seed + 5, 4, (base[0] * 2, base[1] * 2.2), 0.58)
        n = n * 0.76 + n2 * 0.24
        mask = smoothstep(coverage, coverage + softness, n)
        env = smoothstep(y_fade[0] - 0.05, y_fade[0] + 0.10, self.Y) * (1.0 - smoothstep(y_fade[1] - 0.20, y_fade[1], self.Y))
        mask = mask * env * strength
        if sun[0] is not None:
            d = np.sqrt(((self.X - sun[0]) * aspect) ** 2 + ((self.Y - sun[1]) * 0.95) ** 2)
            warm = np.exp(-d * 2.4)
        else:
            warm = np.zeros((self.h, self.w), dtype=np.float32)
        thick = smoothstep(coverage + 0.04, coverage + softness + 0.12, n)
        shade = C(shadow_col)[None, None, :] * (1.0 - bottom_shade * thick[..., None])
        col = shade * (1.0 - warm[..., None]) + C(light_col)[None, None, :] * warm[..., None]
        # brighter cloud rims
        rim = smoothstep(coverage, coverage + 0.06, n) * (1.0 - smoothstep(coverage + 0.05, coverage + 0.17, n))
        col = col + (C(light_col)[None, None, :] * 0.2 + 0.05) * (rim * (0.2 + warm) * 0.7)[..., None]
        self.over(col, mask)

    def ridge_line(self, base_y, amp, seed=0, rough=0.55, peaks=None, freq=3, tilt=0.0, n=None):
        n = n or self.w
        xs = np.linspace(0.0, 1.0, n, dtype=np.float32)
        rng = np.random.default_rng(self.seed * 77 + int(seed) * 131 + 17)
        y = np.zeros(n, dtype=np.float32)
        a, norm, f = 1.0, 0.0, max(1, int(round(freq)))
        for _ in range(6):
            pts = rng.normal(0.0, 1.0, size=f + 2).astype(np.float32)
            xi = xs * f
            i0 = np.floor(xi).astype(int)
            fr = xi - i0
            fr = fr * fr * (3.0 - 2.0 * fr)
            v = pts[i0] * (1.0 - fr) + pts[i0 + 1] * fr
            y += a * v
            norm += a
            a *= rough
            f *= 2
        y /= norm
        if peaks:
            bump = np.zeros_like(xs)
            for cx, hgt, wid in peaks:
                bump += hgt * np.exp(-((xs - cx) / wid) ** 2)
            y -= bump
        y = base_y + y * amp + tilt * (xs - 0.5)
        if n != self.w:
            return y.astype(np.float32)
        return y.astype(np.float32)

    def ridge(self, yline, top_col, bottom_col, seed=0, light_col=None, shadow_col=None,
              light_x=0.25, snow=None, snow_facing=None, haze=None, haze_amt=0.0, texture=0.12,
              alpha=1.0, bottom=1.0, fade_bottom=False, noise_base=(10, 5)):
        top = yline[None, :].astype(np.float32)
        dy = self.Y - top
        mask = smoothstep(-0.0014, 0.0014, dy) * alpha
        if fade_bottom:
            mask *= (1.0 - smoothstep(bottom - 0.08, bottom, self.Y))
        depth = np.clip(dy / np.maximum(0.025, bottom - top), 0.0, 1.0)
        col = C(top_col)[None, None, :] * (1.0 - depth[..., None]) + C(bottom_col)[None, None, :] * depth[..., None]

        slope = np.gradient(yline) * (self.w / self.h)
        if light_x is not None:
            facing = np.clip(0.5 - slope * 2.2, 0.0, 1.0) if light_x < 0.5 else np.clip(0.5 + slope * 2.2, 0.0, 1.0)
            facing = self.blur(np.repeat(facing[None, :], self.h, axis=0), 0.004)[0]
        else:
            facing = np.full(self.w, 0.5, dtype=np.float32)

        if light_col is not None and shadow_col is not None and light_x is not None:
            facing_b = facing[None, :, None]
            shade = C(shadow_col)[None, None, :] * (1.0 - facing_b) + C(light_col)[None, None, :] * facing_b
            # stronger on steep upper faces, fading with depth
            mixf = np.clip((1.0 - depth) ** 1.15 * 0.9 + 0.15, 0.0, 1.0)
            col = col * (1.0 - mixf[..., None]) + shade * mixf[..., None]

        if texture > 0:
            n = self.noise(seed + 11, 4, noise_base, 0.6)
            col = col * (1.0 + (n - 0.5) * texture * 2.3)[..., None]
            n2 = self.noise(seed + 12, 3, (noise_base[0] * 2.7, noise_base[1] * 1.6), 0.62)
            col = col * (1.0 + (n2 - 0.5) * texture * 1.35)[..., None]
            # vertical rock striations following depth
            n3 = self.noise(seed + 14, 3, (noise_base[0] * 1.8, noise_base[1] * 4.0), 0.65)
            col = col * (1.0 + (n3 - 0.5) * texture * 0.9)[..., None]

        if snow is not None:
            sd, thr, s_light, s_shadow = snow
            yr = (yline - float(yline.min())) / max(1e-4, float(yline.max() - yline.min()))
            snow_str = smoothstep(1.0 - thr - 0.20, 1.0 - thr + 0.12, yr)[None, :]
            ns = self.noise(seed + 21, 4, (noise_base[0] * 1.5, noise_base[1] * 1.7), 0.6)
            edge = sd * (0.42 + 0.95 * ns) * snow_str
            smask = (1.0 - smoothstep(edge - 0.008, edge + 0.008, dy)) * smoothstep(-0.004, 0.004, dy)
            smask = np.clip(smask * (0.25 + 0.75 * smoothstep(0.2, 0.85, yr)[None, :]), 0.0, 1.0)
            sf = snow_facing if snow_facing is not None else np.clip(facing, 0.0, 1.0)
            sf_b = sf[None, :, None]
            scol = C(s_shadow)[None, None, :] * (1.0 - sf_b) + C(s_light)[None, None, :] * sf_b
            # subtle snow texture
            scol = scol * (0.92 + 0.16 * ns[..., None])
            col = col * (1.0 - smask[..., None]) + scol * smask[..., None]

        if haze is not None and haze_amt > 0:
            hz = C(haze) * (1.0 - 0.25 * depth[..., None]) if False else C(haze)
            col = col * (1.0 - haze_amt) + hz[None, None, :] * haze_amt

        self.img = self.img * (1.0 - mask[..., None]) + col * mask[..., None]
        return yline

    def fog_band(self, cy, height, col, strength=0.55, seed=0, base=(3.5, 2.5), floor=0.0):
        n = self.noise(seed + 300, 4, base, 0.55)
        band = np.exp(-((self.Y - cy) / height) ** 2) * (0.42 + 0.58 * n)
        a = np.clip(band * strength, 0.0, 0.95)
        if floor > 0:
            a *= smoothstep(floor - 0.005, floor + 0.01, self.Y) if False else 1.0
        self.over(C(col), a)

    def water(self, horizon, stops, seed=0, sun_x=None, sun_col="#ffd18b", glint=0.55,
              wave_amp=0.16, streak_base=(3, 18), calm=0.0, tint_top=None):
        trow = np.clip((np.linspace(0.0, 1.0, self.h, dtype=np.float32) - horizon) / max(1e-3, 1.0 - horizon), 0.0, 1.0)
        pos = np.array([s[0] for s in stops], dtype=np.float32)
        cols = np.stack([C(s[1]) for s in stops])
        base_row = np.stack([np.interp(trow, pos, cols[:, c]) for c in range(3)], axis=-1).astype(np.float32)
        base = np.repeat(base_row[:, None, :], self.w, axis=1)
        rel_y = np.clip((self.Y - horizon) / max(1e-3, 1.0 - horizon), 0.0, 1.0)

        n1 = self.noise(seed + 31, 5, streak_base, 0.58)
        n2 = self.noise(seed + 32, 4, (streak_base[0] * 2.3, streak_base[1] * 2.1), 0.62)
        ripples = (n1 - 0.5) * 2.0
        col = base * (1.0 + ripples[..., None] * wave_amp * (0.35 + 0.65 * rel_y[..., None]))
        # gentle perspective compression: calmer near horizon
        fine = smoothstep(0.58, 0.92, n2) * (0.35 + 0.65 * rel_y)
        col = col + fine[..., None] * (0.055 + 0.03 * glint) * (1.0 - calm * 0.5)

        if sun_x is not None:
            spread = 0.035 + 0.17 * rel_y
            colmask = np.exp(-((self.X - sun_x) / spread) ** 2) * (1.0 - 0.3 * rel_y)
            streak = smoothstep(0.44, 0.80, n2 * 0.62 + n1 * 0.48 + 0.12 * np.sin(self.Y * 170.0 + n1 * 9.0))
            col = col + (colmask * (0.22 + 0.95 * streak) * glint)[..., None] * C(sun_col)[None, None, :]

        if tint_top is not None:
            col = col * (1.0 - (1.0 - rel_y[..., None]) * 0.18) + C(tint_top)[None, None, :] * ((1.0 - rel_y[..., None]) * 0.18)

        mask = smoothstep(horizon - 0.002, horizon + 0.002, self.Y)
        self.img = self.img * (1.0 - mask[..., None]) + col * mask[..., None]

    def stars(self, count=450, y_max=0.6, seed=0, col="#f6f1e4", brightness=1.0, max_y_curve=None):
        rng = np.random.default_rng(self.seed * 333 + seed + 5)
        layer = np.zeros((self.h, self.w), dtype=np.float32)
        xs = rng.random(count)
        ys = rng.random(count)
        # denser toward top, fading near horizon
        ys = y_max * (ys ** 1.25)
        if max_y_curve is not None:
            ys = np.minimum(ys, max_y_curve(xs) - 0.01)
        xs = np.clip(xs, 0.002, 0.998)
        ys = np.clip(ys, 0.002, 0.998)
        mags = rng.random(count) ** 3.2
        for x, y, m in zip(xs, ys, mags):
            px = int(x * (self.w - 1))
            py = int(y * (self.h - 1))
            r = 0 if m < 0.55 else 1
            b = (0.25 + 0.95 * m) * brightness
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    yy, xx = py + dy, px + dx
                    if 0 <= yy < self.h and 0 <= xx < self.w:
                        fall = 1.0 if (dx == 0 and dy == 0) else (0.35 if r == 1 else 0.0)
                        layer[yy, xx] += b * fall
        glow = self.blur(layer, 0.006)
        layer = np.clip(layer + glow * 1.6, 0.0, 2.5)
        self.img = self.img + layer[..., None] * C(col)[None, None, :] * 1.15

    def milky_way(self, cx, cy, angle, length, width, col="#9fb4d8", strength=0.26, seed=0):
        ang = math.radians(angle)
        xr = (self.X - cx) * math.cos(ang) + (self.Y - cy) * math.sin(ang)
        yr = -(self.X - cx) * math.sin(ang) + (self.Y - cy) * math.cos(ang)
        band = np.exp(-(yr / width) ** 2) * np.exp(-(xr / length) ** 2)
        n = self.noise(seed + 501, 5, (4, 4), 0.6)
        dust = self.noise(seed + 502, 4, (7, 5), 0.62)
        tex = np.clip((n - 0.35) * 1.7, 0.0, 1.0) * (1.0 - 0.55 * smoothstep(0.45, 0.85, dust))
        self.img = 1.0 - (1.0 - np.clip(self.img, 0.0, 1.0)) * (1.0 - np.clip(band * tex * strength, 0.0, 0.9)[..., None] * C(col)[None, None, :])

    def aurora(self, ribbons, seed=0, strength=0.9, max_y=0.7):
        """ribbons: list of dicts {y, amp, freq, phase, thick, width, color_top, color_bottom}"""
        addlayer = np.zeros((self.h, self.w, 3), dtype=np.float32)
        for bi, rb in enumerate(ribbons):
            xs = np.linspace(0.0, 1.0, self.w, dtype=np.float32)
            wob = self.noise1d(seed + bi * 7, 4, 3, 0.55)
            curve = rb["y"] + rb["amp"] * np.sin(xs * rb["freq"] * math.tau + rb.get("phase", 0.0)) \
                + rb.get("amp2", 0.035) * np.sin(xs * rb["freq"] * 1.9 * math.tau + 1.3) + wob * 0.035
            # vertical ray structure: high frequency along x, low along y
            rays = self.noise(seed + 40 + bi * 5, 4, (rb.get("ray_freq", 34), 2.2), 0.66)
            rays2 = self.noise(seed + 60 + bi * 5, 3, (rb.get("ray_freq", 34) * 2.4, 3), 0.6)
            ray = 0.28 + 0.72 * smoothstep(0.30, 0.80, rays * 0.72 + rays2 * 0.28)
            dy = self.Y - curve[None, :]
            thick = rb.get("thick", 0.09)
            # curtain: soft upward fade, brighter lower hem with small ragged edge
            hem = curve[None, :] + rb.get("hem", 0.02) + 0.025 * (self.noise(seed + 80 + bi, 3, (12, 2), 0.6) - 0.5)
            below = smoothstep(hem - 0.012, hem + 0.03, self.Y)  # 0 above hem, 1 below
            up = np.exp(-(np.clip(curve[None, :] - self.Y, 0.0, 1.0) / thick) ** 2)
            core = np.exp(-((self.Y - curve[None, :]) / (thick * 0.42)) ** 2) * 0.65
            vprofile = (up * 0.82 + core) * (1.0 - below * 0.94)
            # fade ends horizontally
            left = rb.get("x0", 0.0)
            right = rb.get("x1", 1.0)
            env = smoothstep(left, left + rb.get("fade", 0.12), xs) * (1.0 - smoothstep(right - rb.get("fade", 0.12), right, xs))
            inten = vprofile * ray * env[None, :] * rb.get("strength", 1.0)
            # vertical color gradient: top color -> bottom color
            tcol = np.clip((self.Y - (curve[None, :] - thick)) / max(1e-4, thick * 1.5), 0.0, 1.0)
            ctop = C(rb.get("color_top", "#43f5a8"))
            cbot = C(rb.get("color_bottom", "#8e7bff"))
            ccol = ctop[None, None, :] * (1.0 - tcol[..., None]) + cbot[None, None, :] * tcol[..., None]
            addlayer += inten[..., None] * ccol
        # soft bloom + crisp core
        glow = self.blur(addlayer, 0.018)
        sharp = addlayer
        layer = np.clip(sharp * 0.9 + glow * 0.85, 0.0, 1.4) * strength
        self.screen(layer, 1.0)
        # mask out below max_y if required
        return addlayer

    def pines(self, xs, base_ys, heights, widths, col, seed=0, alpha=1.0, blur=0.0, jitter=0.25, color_fn=None):
        """Paint a row of conifer silhouettes. xs/y are normalized arrays."""
        rng = np.random.default_rng(self.seed * 991 + seed + 3)

        def draw(d, w, h, layer):
            for i, (x, by, ht, wd) in enumerate(zip(xs, base_ys, heights, widths)):
                px = x * w
                if isinstance(by, np.ndarray):
                    py = float(by[min(w - 1, max(0, int(px)))]) * h
                else:
                    py = by * h
                ph = ht * h * (1.0 + rng.uniform(-jitter, jitter) * 0.3)
                pw = wd * w * (1.0 + rng.uniform(-jitter, jitter) * 0.25)
                c = C(col if color_fn is None else color_fn(i, x))
                rgba = tuple(int(v * 255) for v in c) + (int(255 * alpha),)
                # layered triangular boughs for a classic spruce silhouette
                tiers = 5
                for t in range(tiers):
                    frac = t / tiers
                    top = py - ph * (1.0 - frac * 0.78)
                    bot = py - ph * (0.58 - frac * 0.62)
                    half = pw * (0.16 + 0.84 * frac) * 0.62
                    d.polygon([(px, top), (px - half, bot), (px + half, bot)], fill=rgba)
                # trunk
                d.rectangle([px - pw * 0.035, py - ph * 0.16, px + pw * 0.035, py + ph * 0.02], fill=rgba)

        self.overlay(draw, blur=blur * min(self.w, self.h), mode="over", strength=1.0)

    # ───────────────────────── terrain polygons ─────────────────────────
    def poly_mask(self, pts, blur_px=0.7):
        im = Image.new("L", (self.w, self.h), 0)
        d = ImageDraw.Draw(im)
        d.polygon([(float(x) * self.w, float(y) * self.h) for x, y in pts], fill=255)
        if blur_px > 0:
            im = im.filter(ImageFilter.GaussianBlur(blur_px))
        return np.asarray(im, dtype=np.float32) / 255.0

    def paint_poly(self, pts, c_top, c_bot, seed=0, tex=0.16, light_col=None, shadow_col=None,
                   light_x=0.25, rim_col=None, rim_strength=0.55, rim_px=3, rim_blur=1.4,
                   alpha=1.0, y_top=None, y_bot=None, edge_side="left", haze=None, haze_amt=0.0,
                   noise_base=(10, 6), blend_mode="over"):
        mask = self.poly_mask(pts)
        ys = [p[1] for p in pts]
        yt = min(ys) if y_top is None else y_top
        yb = max(ys) if y_bot is None else y_bot
        depth = np.clip((self.Y - yt) / max(1e-3, yb - yt), 0.0, 1.0)
        col = C(c_top)[None, None, :] * (1.0 - depth[..., None]) + C(c_bot)[None, None, :] * depth[..., None]

        if light_col is not None and shadow_col is not None:
            # vertical light from the sun side + textured facets
            facet = self.noise(seed + 4, 4, (noise_base[0] * 1.4, noise_base[1] * 1.2), 0.6)
            lit = np.clip((facet - 0.35) * 1.7, 0.0, 1.0)
            lc = C(shadow_col)[None, None, :] * (1.0 - lit[..., None]) + C(light_col)[None, None, :] * lit[..., None]
            # side gradient (nearer sun side is brighter, fading towards depth)
            if light_x is not None:
                xs = [p[0] for p in pts]
                x0, x1 = min(xs), max(xs)
                rel = np.clip((self.X - x0) / max(1e-3, x1 - x0), 0.0, 1.0)
                side = 1.0 - np.abs(rel - light_x) * 1.45 if light_x < 0.5 else 1.0 - np.abs(rel - light_x) * 1.45
                side = np.clip(side + 0.28, 0.0, 1.0)
            else:
                side = 1.0
            col = col * (1.0 - 0.55) + lc * 0.55
            col = col * (0.72 + 0.42 * side[..., None] if isinstance(side, np.ndarray) else 1.0)

        if tex > 0:
            n = self.noise(seed + 11, 4, noise_base, 0.62)
            n2 = self.noise(seed + 12, 3, (noise_base[0] * 2.6, noise_base[1] * 2.4), 0.62)
            n3 = self.noise(seed + 13, 3, (noise_base[0] * 0.9, noise_base[1] * 3.2), 0.66)
            col = col * (1.0 + (n - 0.5) * tex * 2.2 + (n2 - 0.5) * tex * 1.2 + (n3 - 0.5) * tex * 0.9)[..., None]

        if haze is not None and haze_amt > 0:
            col = col * (1.0 - haze_amt) + C(haze)[None, None, :] * haze_amt

        a = mask[..., None] * alpha
        if blend_mode == "over":
            self.img = self.img * (1.0 - a) + col * a
        else:
            self.img = self.img + col * a

        if rim_col is not None:
            # background-local edge detection: mask minus a shifted mask
            axis = 1 if edge_side in ("left", "right") else 0
            sign = -1 if edge_side in ("left", "top") else 1
            other = np.roll(mask, sign * rim_px, axis=axis)
            edge = np.clip(mask - other, 0.0, 1.0)
            edge = self.blur(edge, rim_blur / min(self.w, self.h))
            self.img = self.img + edge[..., None] * C(rim_col)[None, None, :] * rim_strength
        return mask

    def edge_mask(self, pts, blur_px=0.7):
        return self.poly_mask(pts, blur_px)

    # ───────────────────────── film finish ─────────────────────────
    def finish(self, grain=0.016, vignette=0.32, bloom=0.22, bloom_thresh=0.74, contrast=1.05,
               saturation=1.06, temperature=0.0, lift=(0.010, 0.008, 0.006), bloom_radius=0.02, exposure=1.0):
        img = np.clip(self.img * exposure, 0.0, 1.4).astype(np.float32)
        if bloom > 0:
            bright = np.clip(img - bloom_thresh, 0.0, 1.0)
            bl = self.blur(bright, bloom_radius)
            img = 1.0 - (1.0 - np.clip(img, 0.0, 1.0)) * (1.0 - np.clip(bl * bloom * 1.9, 0.0, 0.92))
        img = np.clip(img, 0.0, 1.0)
        # soft filmic shoulder
        img = img * img * (3.0 - 2.0 * img) * 0.28 + img * 0.72
        # S-curve contrast around 0.46
        img = (img - 0.46) * contrast + 0.46
        # saturation
        lum = img[..., 0:1] * 0.2126 + img[..., 1:2] * 0.7152 + img[..., 2:3] * 0.0722
        img = lum + (img - lum) * saturation
        if temperature:
            img = img + np.array([temperature, temperature * 0.38, -temperature * 0.5], dtype=np.float32)[None, None, :]
        # lifted matte blacks
        img = img + (1.0 - np.clip(img, 0.0, 1.0)) * np.array(lift, dtype=np.float32)[None, None, :]
        img = np.clip(img, 0.0, 1.0)
        if vignette > 0:
            r2 = ((self.X - 0.5) * 1.04) ** 2 + ((self.Y - 0.5) * 0.98) ** 2
            v = 1.0 - vignette * smoothstep(0.14, 0.72, r2) * 1.08
            img = img * v[..., None]
        # organic film grain: soft-ish luminance grain + light chroma grain
        rng = np.random.default_rng(int(self.seed) + 4242)
        g = rng.normal(0.0, grain, (self.h, self.w, 1)).astype(np.float32)
        gc = rng.normal(0.0, grain * 0.32, (self.h, self.w, 3)).astype(np.float32)
        g = self.blur(np.repeat(g, 3, axis=2), 0.0006) * 1.15
        img = img + g * (0.75 + 0.6 * (1.0 - np.abs(lum * 2.0 - 1.0))) + gc
        return np.clip(img, 0.0, 1.0)

    def save(self, path, quality=88, preview=None, **finish_kwargs):
        arr = self.finish(**finish_kwargs)
        out = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGB")
        if path.lower().endswith(".png"):
            out.save(path)
        else:
            out.save(path, "WEBP", quality=quality, method=6)
        if preview:
            out.save(preview, "JPEG", quality=88)
        return out


# ───────────────────────── shared scene helpers ─────────────────────────
def blob_mask(art, cx, cy, rx, ry, soft=0.2):
    d = np.sqrt(((art.X - cx) / rx) ** 2 + ((art.Y - cy) / ry) ** 2)
    return 1.0 - smoothstep(1.0 - soft, 1.0 + soft * 0.2, d)


def draw_sun_disc(art, cx, cy, r, col="#fff4d6", glow_col="#ffbf6b", glow=1.0):
    px, py = cx * art.w, cy * art.h
    rr = r * min(art.w, art.h)

    def fn(d, w, h, layer):
        c = tuple(int(v * 255) for v in C(col)) + (255,)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=c)

    art.overlay(fn, blur=min(art.w, art.h) * 0.0025)
    art.add_glow(cx, cy, r * 2.8, r * 2.8, glow_col, 0.22 * glow, 1.7)
    art.add_glow(cx, cy, r * 1.35, r * 1.35, glow_col, 0.34 * glow, 1.9)


def bezier(p0, p1, p2, p3, n=120):
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return ((1 - t) ** 3) * np.array(p0) + 3 * ((1 - t) ** 2) * t * np.array(p1) + 3 * (1 - t) * t * t * np.array(p2) + (t ** 3) * np.array(p3)


def draw_ribbon_road(art, pts_xy, width_fn, col_asphalt, col_light, col_edge="#f4ead8", edge=True, center_dash=True, blur=0.0):
    """pts_xy: Nx2 normalized points along road centerline. width_fn(t) -> half width in px."""
    n = len(pts_xy)
    px_pts = [(float(x) * art.w, float(y) * art.h) for x, y in pts_xy]
    widths = [width_fn(i / (n - 1)) for i in range(n)]

    def draw_road(d, w, h, layer):
        left, right = [], []
        for (px, py), half in zip(px_pts, widths):
            left.append((px - half, py))
            right.append((px + half, py))
        poly = left + right[::-1]
        d.polygon(poly, fill=tuple(int(v * 255) for v in C(col_asphalt)) + (255,))

    art.overlay(draw_road, blur=blur)


def glow_dots(art, dots, blur_frac=0.012, strength=1.0, mode="screen"):
    """dots: list of (x_norm, y_norm, radius_px_norm, '#hex', intensity)"""
    layer = Image.new("RGB", (art.w, art.h), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    m = min(art.w, art.h)
    for x, y, r, col, inten in dots:
        px, py, rr = x * art.w, y * art.h, r * m
        c = tuple(int(min(1.0, v * inten) * 255) for v in C(col))
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=c)
    if blur_frac > 0:
        layer = layer.filter(ImageFilter.GaussianBlur(blur_frac * m))
    arr = np.asarray(layer, dtype=np.float32) / 255.0
    if mode == "add":
        art.img = art.img + arr * strength
    else:
        art.screen(arr, strength)
