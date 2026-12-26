"""Generate the app icon and the self-test sample images (no third-party artwork needed).

    .venv-build\\Scripts\\python tools\\make_icon.py

Writes build/icon.ico, src/florasort/resources/icon.png, and resources/sample.jpg +
sample.heic (a drawn leaf, used by `florasort-cli selftest` and the runtime test to check decoding).
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "src" / "florasort" / "resources"
GREEN, GREEN_LIGHT, DARK, PALE = (45, 122, 77), (56, 141, 90), (26, 68, 43), (227, 241, 232)


def _half_width(t: float) -> float:
    """Normalized ovate-elliptic leaf half-width for t in [0, 1] (base to apex)."""
    if t <= 0.0 or t >= 1.0:
        return 0.0
    p, q = 0.86, 1.06
    t_max = p / (p + q)
    peak = (t_max ** p) * ((1.0 - t_max) ** q)
    return ((t ** p) * ((1.0 - t) ** q)) / peak


def _tapered_stroke(draw: ImageDraw.ImageDraw, pts: list[tuple[float, float]], r0: float, r1: float, fill) -> None:
    """Draw a smooth anti-aliased tapered curve with rounded end caps."""
    n = len(pts)
    if n < 2:
        return
    left, right = [], []
    for i, (x, y) in enumerate(pts):
        u = i / (n - 1)
        r = r0 + (r1 - r0) * u
        x0, y0 = pts[max(0, i - 1)]
        x1, y1 = pts[min(n - 1, i + 1)]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        left.append((x + nx * r, y + ny * r))
        right.append((x - nx * r, y - ny * r))
    draw.polygon(left + list(reversed(right)), fill=fill)
    for (x, y), r in ((pts[0], r0), (pts[-1], r1)):
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def leaf(size: int, bg=None) -> Image.Image:
    s = size * 4  # draw large, then downsample for smooth edges
    im = Image.new("RGBA", (s, s), bg or (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if bg is None:
        d.rounded_rectangle([0, 0, s - 1, s - 1], radius=round(s * 0.22), fill=PALE + (255,))

    a = math.radians(36)
    ca, sa = math.cos(a), math.sin(a)
    # Shift blade slightly up-right so blade + petiole sit optically centered
    cx = s * 0.5 + s * 0.052 * sa
    cy = s * 0.5 - s * 0.052 * ca
    h, w = s * 0.365, s * 0.245

    def to_xy(lx: float, t: float) -> tuple[float, float]:
        ly = (0.5 - t) * 2.0 * h
        return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)

    # Two-tone botanical blade (lit upper-left half, deeper lower-right half)
    steps = 160
    right_edge = [to_xy(w * _half_width(i / steps), i / steps) for i in range(steps + 1)]
    left_edge = [to_xy(-w * _half_width(i / steps), i / steps) for i in range(steps + 1)]
    d.polygon(right_edge + list(reversed(left_edge)), fill=GREEN + (255,))
    d.polygon(left_edge + [to_xy(0.0, 1.0), to_xy(0.0, 0.0)], fill=GREEN_LIGHT + (255,))

    # Tapered petiole + midrib stopping cleanly inside the apex
    midrib = [to_xy(0.0, -0.145 + 1.005 * (i / 24)) for i in range(25)]
    _tapered_stroke(d, midrib, r0=s * 0.0155, r1=s * 0.0042, fill=DARK + (255,))

    # Four pairs of gently curved lateral veins scaled to stay strictly inside the leaf margin
    vein_specs = (
        (0.17, 0.33, 0.66, 0.92),
        (0.34, 0.50, 0.69, 1.00),
        (0.51, 0.66, 0.66, 0.90),
        (0.67, 0.79, 0.56, 0.78),
    )
    for t0, t1, reach, thick in vein_specs:
        x_end = w * _half_width(t1) * reach
        t_ctrl = t0 + (t1 - t0) * 0.38
        x_ctrl = x_end * 0.54
        for side in (-1.0, 1.0):
            pts = []
            for j in range(19):
                u = j / 18.0
                inv = 1.0 - u
                lx = side * (2.0 * inv * u * x_ctrl + u * u * x_end)
                lt = inv * inv * t0 + 2.0 * inv * u * t_ctrl + u * u * t1
                pts.append(to_xy(lx, lt))
            _tapered_stroke(d, pts, r0=s * 0.0082 * thick, r1=s * 0.0036 * thick, fill=DARK + (255,))

    return im.resize((size, size), Image.LANCZOS)


def main() -> None:
    (ROOT / "build").mkdir(exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    icon = leaf(256)
    icon.save(ROOT / "build" / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    icon.save(RES / "icon.png")

    photo = Image.new("RGB", (800, 600), (88, 120, 70))
    bg = photo.filter(ImageFilter.GaussianBlur(2))
    sample = leaf(560, bg=(0, 0, 0, 0))
    bg.paste(sample, (120, 20), sample)
    bg.save(RES / "sample.jpg", "JPEG", quality=88)
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        bg.save(RES / "sample.heic", format="HEIF", quality=80)
    except Exception as exc:  # HEIC encoding is optional for building; selftest reports it
        print("sample.heic not written:", exc)
    print("icon and samples written")


if __name__ == "__main__":
    main()
