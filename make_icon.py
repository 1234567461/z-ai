#!/usr/bin/env python3
"""生成 ZAI 专业图标：PNG / ICO / ICNS 多尺寸。"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)

S = 1024  # 高分辨率母版


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def gradient_bg(size):
    """对角渐变背景。"""
    img = Image.new("RGB", (size, size))
    px = img.load()
    c1 = (16, 24, 40)    # 深蓝
    c2 = (28, 60, 92)    # 蓝色
    for y in range(size):
        for x in range(size):
            t = (x + y) / (2 * size)
            px[x, y] = lerp(c1, c2, t)
    return img


def find_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_icon(size):
    img = gradient_bg(size).convert("RGBA")
    d = ImageDraw.Draw(img)
    s = size / S

    # 圆角外框（发光边）
    pad = int(60 * s)
    radius = int(190 * s)
    box = [pad, pad, size - pad, size - pad]
    d.rounded_rectangle(box, radius=radius, outline=(90, 209, 255, 255), width=max(1, int(14 * s)))

    # 内层细框
    pad2 = int(90 * s)
    d.rounded_rectangle([pad2, pad2, size - pad2, size - pad2], radius=int(150 * s),
                        outline=(90, 209, 255, 90), width=max(1, int(4 * s)))

    # 神经网络节点装饰（左上、右下）
    nodes = [(int(250 * s), int(250 * s)), (int(774 * s), int(774 * s)),
             (int(774 * s), int(250 * s)), (int(250 * s), int(774 * s))]
    for nx, ny in nodes:
        r = int(10 * s)
        d.ellipse([nx - r, ny - r, nx + r, ny + r], fill=(90, 209, 255, 180))
    # 连线
    d.line([nodes[0], nodes[2]], fill=(90, 209, 255, 70), width=max(1, int(3 * s)))
    d.line([nodes[1], nodes[3]], fill=(90, 209, 255, 70), width=max(1, int(3 * s)))

    # 中央 Z
    font = find_font(int(520 * s))
    text = "Z"
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) / 2 - bbox[0]
    y = (size - th) / 2 - bbox[1] - int(10 * s)

    # 文字发光
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.text((x, y), text, font=font, fill=(90, 209, 255, 255))
    glow = glow.filter(ImageFilter.GaussianBlur(int(28 * s)))
    img = Image.alpha_composite(img, glow)

    d = ImageDraw.Draw(img)
    d.text((x, y), text, font=font, fill=(230, 248, 255, 255))
    return img


def main():
    master = draw_icon(S)
    # PNG 多尺寸
    for sz in [16, 32, 48, 64, 128, 256, 512, 1024]:
        master.resize((sz, sz), Image.LANCZOS).save(ASSETS / f"icon_{sz}.png")
    master.resize((512, 512), Image.LANCZOS).save(ASSETS / "icon.png")
    # ICO (Windows)
    ico_sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    master.resize((256, 256), Image.LANCZOS).save(
        ASSETS / "icon.ico", sizes=ico_sizes
    )
    # ICNS (macOS)
    icns_sizes = [16, 32, 64, 128, 256, 512, 1024]
    master.resize((1024, 1024), Image.LANCZOS).save(
        ASSETS / "icon.icns", sizes=[(s, s) for s in icns_sizes]
    )
    print("图标已生成:")
    for p in sorted(ASSETS.iterdir()):
        print(f"  {p.name:14} {p.stat().st_size:>8} bytes")


if __name__ == "__main__":
    main()
