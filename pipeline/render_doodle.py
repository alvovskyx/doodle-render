#!/usr/bin/env python3
"""Long-form doodle explainer, 16:9: one FLUX line drawing per scene on paper, slow push-in, handwritten caption, voice per scene.

Usage: render_doodle.py script.json assets_dir out.mp4
assets_dir: img_NN.jpg (cf_image.py) and vo/lNNN.wav (silero_tts.py), one per scene in script["scenes"].
Runs on GitHub Actions (public alvovskyx/doodle-render; needs only Pillow, numpy, ffmpeg).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from music import loop_music, whooshes  # noqa: E402

W, H, FPS = 1920, 1080, 30
PAPER = (251, 250, 246)
FONT = Path(__file__).parent / "fonts" / "Caveat.ttf"
GAP, TAIL = 0.45, 1.6  # pause after each line; hold on the last frame


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def dur(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                capture_output=True, text=True, check=True).stdout)


def frame(img: Path, dst: Path) -> None:
    """Drawing multiplied into paper so the model's white background disappears.
    16:9 art (FLUX.2 wide) covers the whole frame; square art (FLUX.1) sits centred."""
    paper = Image.new("RGB", (W, H), PAPER)
    src = Image.open(img).convert("L")
    if src.width / src.height > 1.5:
        s = max(W / src.width, H / src.height)
        art = src.resize((round(src.width * s), round(src.height * s)), Image.LANCZOS)
        art = art.crop(((art.width - W) // 2, (art.height - H) // 2, (art.width - W) // 2 + W, (art.height - H) // 2 + H))
        x = y = 0
    else:
        side = 900
        art, x, y = src.resize((side, side), Image.LANCZOS), (W - 900) // 2, 20
    art = art.point(lambda v: min(255, int(v * 255 / 205))).convert("RGB")  # greyish model backgrounds -> paper white
    paper.paste(ImageChops.multiply(paper.crop((x, y, x + art.width, y + art.height)), art), (x, y))
    paper.save(dst)


def caption(text: str, dst: Path) -> None:
    im = Image.new("RGBA", (W, 150), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    size = 88
    f = ImageFont.truetype(str(FONT), size)
    while d.textlength(text, font=f) > W - 240 and size > 50:
        size -= 4
        f = ImageFont.truetype(str(FONT), size)
    if text:  # paper plate so the caption stays readable over full-frame art
        tw = d.textlength(text, font=f)
        d.rounded_rectangle((W / 2 - tw / 2 - 36, 75 - size * 0.62, W / 2 + tw / 2 + 36, 75 + size * 0.62), radius=18, fill=PAPER + (225,))
    d.text((W / 2, 75), text, font=f, fill=(20, 20, 20, 255), anchor="mm")
    im.save(dst)


def render(script: dict, assets: Path, out: Path) -> dict:
    scenes = script["scenes"]
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        segs, cuts, acc = [], [], 0.0
        for i, sc in enumerate(scenes):
            vo = assets / "vo" / f"l{i:03d}.wav"
            d = dur(vo) + (TAIL if i == len(scenes) - 1 else script.get("gap", GAP))
            fr, cap, seg = tmp / f"f{i}.png", tmp / f"c{i}.png", tmp / f"s{i}.mp4"
            frame(assets / f"img_{i:02d}.jpg", fr)
            caption(sc.get("cap", ""), cap)
            n = max(int(d * FPS), 1)
            push = f"zoompan=z='1+0.05*on/{n}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={W}x{H}:fps={FPS}"
            run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", str(FPS), "-i", str(fr), "-i", str(cap), "-i", str(vo),
                 "-filter_complex", f"[0:v]scale={W}:{H},{push},trim=duration={d:.3f}[b];[b][1:v]overlay=0:{H - 165}:enable='gte(t,0.25)'[v];"
                 f"[2:a]aresample=44100,apad[a]",
                 "-map", "[v]", "-map", "[a]", "-t", f"{d:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "160k", "-ac", "2", str(seg)])
            segs.append(seg)
            if i:
                cuts.append(acc)
            acc += d
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{s}'\n" for s in segs))
        cut = tmp / "cut.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(cut)])
        total = dur(cut)
        bed, sfx = tmp / "bed.wav", tmp / "sfx.wav"
        loop_music(total, bed, script.get("bpm", 84))
        whooshes(cuts, total, sfx)
        run(["ffmpeg", "-v", "error", "-y", "-i", str(cut), "-i", str(bed), "-i", str(sfx), "-filter_complex",
             "[0:a]asplit[v][vk];[1:a]volume=0.22[m0];[m0][vk]sidechaincompress=threshold=0.04:ratio=5:attack=15:release=350[m];"
             "[2:a]volume=0.25[s];[v][m][s]amix=inputs=3:normalize=0:duration=first,loudnorm=I=-14:TP=-1.5[a]",
             "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)])
    meta = {**{k: v for k, v in script.items() if k != "scenes"}, "file": str(out), "renderer": "render_doodle v1",
            "duration": round(total, 1), "scenes": len(scenes), "credits": ["images: FLUX.1 schnell via Cloudflare Workers AI", "voice: Silero v4_ru"]}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


if __name__ == "__main__":
    m = render(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3]))
    print(m["file"], m["duration"], "s")
