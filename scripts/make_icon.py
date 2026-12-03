"""Draws Cameo's icon: a figure standing in front of a checkerboard (the "transparent"
background it was cut out of). Writes assets/icon.png and assets/cameo.ico, and the Store logos in packaging/msix/store.

    python scripts/make_icon.py   (needs Pillow)
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

S = 1024
out = Path(__file__).resolve().parent.parent / "assets"


def rounded_mask(size, radius):
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size - 1, size - 1], radius, fill=255)
    return m


# Background: a dark checkerboard fading out towards the top.
bg = Image.new("RGBA", (S, S), (34, 38, 48, 255))
d = ImageDraw.Draw(bg)
cell = S // 8
for y in range(8):
    for x in range(8):
        if (x + y) % 2:
            d.rectangle([x * cell, y * cell, (x + 1) * cell, (y + 1) * cell], fill=(52, 58, 72, 255))

# The figure: head and shoulders, standing on the bottom edge.
fig = Image.new("L", (S, S), 0)
f = ImageDraw.Draw(fig)
cx = S // 2
f.ellipse([cx - 150, 190, cx + 150, 490], fill=255)  # head
f.rounded_rectangle([cx - 300, 540, cx + 300, S + 200], 260, fill=255)  # body

# A soft amber glow behind it, then the figure itself in a warm gradient.
glow = fig.filter(ImageFilter.GaussianBlur(40))
bg.paste((255, 176, 64, 255), (0, 0), glow.point(lambda v: int(v * 0.55)))
grad = Image.new("RGBA", (S, S))
gd = ImageDraw.Draw(grad)
for y in range(S):
    t = y / S
    gd.line([(0, y), (S, y)], fill=(255, int(214 - 70 * t), int(120 - 80 * t), 255))
bg.paste(grad, (0, 0), fig)

icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
icon.paste(bg, (0, 0), rounded_mask(S, 200))
out.mkdir(exist_ok=True)
icon.resize((256, 256), Image.LANCZOS).save(out / "icon.png")
icon.save(out / "cameo.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
store = out.parent / "packaging" / "msix" / "store"
store.mkdir(parents=True, exist_ok=True)
for n in (300, 1080):  # the Store listing's 1:1 box art
    icon.resize((n, n), Image.LANCZOS).save(store / f"store-logo-{n}.png")
print("wrote", out / "icon.png", out / "cameo.ico", "and the Store logos")
