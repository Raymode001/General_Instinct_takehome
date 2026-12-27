"""The demo video, cut from existing clips only (nothing is driven here). Writes outputs/demo/demo.mp4 and stills.png"""
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT, W, H, FPS = ROOT / "outputs/demo", 1280, 720, 30
DARK, WHITE, GREY, AMBER, GREEN, RED = "#191919", "#ffffff", "#b8b8b8", "#f2a600", "#4cc46a", "#ff8080"


def font(size, bold=False):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def wrap(d, text, f, width):
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            if d.textlength(f"{line} {word}".strip(), font=f) > width:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        lines.append(line)
    return "\n".join(lines)


def tag(d, speed, right, y):
    """Every clip says how fast it plays."""
    text = "real time" if speed == 1 else f"sped up {speed:g}x"
    f = font(24, True)
    w = d.textlength(text, font=f)
    d.rounded_rectangle((right - w - 28, y, right, y + 42), 8, fill="#3a3a3a" if speed == 1 else AMBER)
    d.text((right - w / 2 - 14, y + 21), text, font=f, fill=WHITE if speed == 1 else DARK, anchor="mm")


def wide(title, text, speed, size, y=0):
    """Wide clip on top, caption band below."""
    page = Image.new("RGB", (W, H), DARK)
    d = ImageDraw.Draw(page)
    top = y + size[1]
    d.text((32, top + (12 if H - top < 140 else 26)), title, font=font(30, True), fill=WHITE)
    d.multiline_text((32, top + (54 if H - top < 140 else 74)), wrap(d, text, font(25), W - 64), font=font(25), fill=GREY, spacing=6)
    tag(d, speed, W - 32, top + (12 if H - top < 140 else 26))
    return page, ((W - size[0]) // 2, y), size


def tall(title, result, colour, text, speed):
    """Tall clip on the left, caption on the right."""
    page = Image.new("RGB", (W, H), DARK)
    d = ImageDraw.Draw(page)
    d.multiline_text((670, 90), wrap(d, title, font(42, True), 570), font=font(42, True), fill=WHITE, spacing=8)
    d.text((670, 220), result, font=font(34, True), fill=colour)
    d.multiline_text((670, 290), wrap(d, text, font(29), 570), font=font(29), fill=GREY, spacing=12)
    tag(d, speed, W - 32, H - 74)
    return page, (0, 0), (626, 720)


def chart():
    page = Image.new("RGB", (W, H), WHITE)
    img = Image.open(ROOT / "outputs/final/results.png").convert("RGB")
    img.thumbnail((1180, 603), Image.LANCZOS)
    page.paste(img, ((W - img.width) // 2, 8))
    d = ImageDraw.Draw(page)
    d.rectangle((0, 616, W, H), fill=DARK)
    d.text((W // 2, 650), "3 seeds: differences not proven", font=font(38, True), fill=WHITE, anchor="mm")
    d.text((W // 2, 693), "The 95 % intervals of IQL minus each other policy all include zero", font=font(23), fill=GREY, anchor="mm")
    return page


R = ROOT / "outputs"
PARTS = [   # clip, seconds, speed, page
    (R / "test3_scripted_placement.mp4", 15, 1.4, wide("1. The task: move the panel from the rack to the green target",
        "Scripted expert: it sees exact positions and wall force from the simulator. Final test: 100 of 100 placed.", 1.4, (1060, 596))),
    (R / "stage4_side_by_side.mp4", 25, 1, wide("2. Synthetic UMI recording, and the robot replaying it",
        "Left and middle: a simulated hand-held recording, seen from the wrist and from the side.\n"
        "Right: the robot replays the converted movements. Replays like this one are the training data.", 1, (1280, 496))),
    (R / "bc/typical_failure.mp4", 15, 2.2, tall("3. First cloned policy (BC)", "Freezes", RED,
        "It stops about 2 cm before the panel and stays there until the time runs out.\nThis first version placed no panels.", 2.2)),
    (R / "final/iql_success.mp4", 22.5, 1, tall("4. Offline RL (IQL)", "Success", GREEN,
        "Final test, start 40000.\nIQL learns which recorded moves worked out better and copies those more.\nPlaced 23 of 100 on average.", 1)),
    (R / "final/iql_typical_failure.mp4", 22.5, 1, tall("4. Offline RL (IQL)", "Typical failure", RED,
        "Final test, start 40006.\nThe panel reaches the wall, but the attachment between tool and panel breaks on contact.\nThis is the most common failure.", 1)),
    (R / "final/bc_successes_success.mp4", 22.5, 1, tall("5. BC on successful runs only", "Success", GREEN,
        "Final test, start 40000, the same start as the IQL success.\nThis policy only copies runs that placed the panel.\nPlaced 30 of 100 on average.", 1)),
    (R / "final/bc_successes_typical_failure.mp4", 22.5, 1, tall("5. BC on successful runs only", "Typical failure", RED,
        "Final test, start 40003.\nThe same problem: the attachment breaks at the wall.\nThis is the most common failure here too.", 1)),
    (None, 15, 1, chart()),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stills = []
    with imageio.get_writer(OUT / "demo.mp4", fps=FPS, codec="libx264", quality=None, macro_block_size=8,
                            output_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart"]) as out:
        for clip, seconds, speed, page in PARTS:
            n = round(seconds * FPS)
            if clip is None:
                frame = np.asarray(page)
                for _ in range(n):
                    out.append_data(frame)
                stills.append(page)
                continue
            with imageio.get_reader(clip) as r:
                fps, frames, (page, at, size) = r.get_meta_data()["fps"], iter(r), page
                got, frame, shown = 0, next(frames), 0
                for k in range(n):
                    while got < int(k / FPS * speed * fps + 1e-6) and (new := next(frames, None)) is not None:
                        got, frame = got + 1, new          # the last picture stays if the clip is shorter
                    if k == 0 or got != shown:
                        canvas, shown = page.copy(), got
                        canvas.paste(Image.fromarray(frame).resize(size, Image.LANCZOS), at)
                        data = np.asarray(canvas)
                    out.append_data(data)
                    if k == round(n * (0.985 if "failure" in clip.name else 0.55)):
                        stills.append(canvas)
                left = sum(1 for _ in frames)
            print(f"{clip.name}: {(got + 1) / fps:.1f} s of the clip at {speed:g}x in a {seconds} s part, {left} pictures left out")
    sheet = Image.new("RGB", (2 * 800 + 30, 4 * 450 + 50), "#ffffff")
    for k, s in enumerate(stills):
        sheet.paste(s.resize((800, 450), Image.LANCZOS), (10 + k % 2 * 810, 10 + k // 2 * 460))
    sheet.save(OUT / "stills.png")
    size = (OUT / "demo.mp4").stat().st_size / 1e6
    with imageio.get_reader(OUT / "demo.mp4") as r:
        m = r.get_meta_data()
    print(f"demo.mp4: {m['duration']:.1f} s, {m['size']}, {m['codec']}, {size:.1f} MB")


if __name__ == "__main__":
    main()
