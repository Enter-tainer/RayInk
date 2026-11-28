"""Procedural demo picture (no external assets): colour fields, shapes and rings."""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def hsv(h, s, v):
    h6 = (h % 1.0) * 6.0
    k = np.stack([(5 + h6) % 6, (3 + h6) % 6, (1 + h6) % 6], axis=-1)
    return v[..., None] * (1 - s[..., None] * np.clip(np.minimum(k, 4 - k), 0, 1))

def main(path, n=2000):
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n * 2 - 1
    v = (y + 0.5) / n * 2 - 1
    r = np.hypot(u, v)
    a = np.arctan2(v, u)
    # sky-to-sea gradient background with a sun
    sky = hsv(0.58 - 0.10 * (v + 1) / 2, 0.55 + 0.35 * (v + 1) / 2, 0.95 - 0.25 * (v + 1) / 2)
    sun = np.exp(-((u - 0.35) ** 2 + (v + 0.38) ** 2) / 0.02)
    img = sky + sun[..., None] * np.array([1.0, 0.75, 0.2])
    # hills
    for k, (amp, freq, base, col) in enumerate([(0.10, 3.1, 0.25, (0.10, 0.45, 0.20)), (0.07, 5.3, 0.42, (0.05, 0.35, 0.12)), (0.05, 8.7, 0.60, (0.25, 0.20, 0.05))]):
        edge = base + amp * np.sin(freq * u * np.pi + k) + 0.03 * np.sin(17 * u + 2 * k)
        m = v > edge
        shade = 0.75 + 0.25 * np.sin(40 * u + 25 * v)
        img[m] = np.array(col) * shade[m][:, None] * 1.6
    # colour discs
    for cx, cy, rad, col in [(-0.55, -0.45, 0.16, (1, 0, 0)), (-0.2, -0.62, 0.12, (0, 1, 0)), (0.62, 0.1, 0.14, (0, 0, 1)),
                             (-0.68, 0.2, 0.12, (1, 1, 0)), (0.1, 0.7, 0.13, (1, 0, 1)), (0.55, 0.6, 0.12, (0, 1, 1)), (-0.3, 0.55, 0.11, (1, 1, 1))]:
        m = (u - cx) ** 2 + (v - cy) ** 2 < rad ** 2
        img[m] = col
    # rainbow ring near the rim and a grey scale ring inside
    ring = (r > 0.86) & (r < 0.96)
    img[ring] = hsv(a / (2 * np.pi), np.ones_like(r), np.ones_like(r))[ring]
    g = (r > 0.44) & (r < 0.49)
    img[g] = (np.floor(((a / (2 * np.pi)) % 1.0) * 12) / 11.0)[g][:, None]
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", n // 14)
        d = ImageDraw.Draw(im)
        d.text((n * 0.5, n * 0.80), "RAYINK", fill=(255, 255, 255), font=font, anchor="mm")
    except Exception:
        pass
    im.save(path)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/demo.png")
