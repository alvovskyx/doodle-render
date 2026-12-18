#!/usr/bin/env python3
"""Long-form cinematic explainer, 16:9: one painterly FLUX picture per scene turned into a 2.5D camera move
(Depth Anything V2 depth map -> per-pixel parallax), crossfades, teal/amber grade + vignette + film grain,
clean lower-third captions, chapter title cards, drone + soft arpeggio bed ducked under the voice.

Usage: render_cine.py script.json assets_dir out.mp4 [--scenes N]   (--scenes: render only the first N, for previews)
assets_dir: img_NN.jpg, vo/lNNN.wav; depth_NN.png is written there on first use (cache).
Depth model: $DEPTH_ONNX or ./depth.onnx (onnx-community/depth-anything-v2-small, Apache-2.0; downloaded if missing).
Runs on GitHub Actions (public alvovskyx/doodle-render): numpy, pillow, opencv-python-headless, onnxruntime, ffmpeg.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from music import MOODS, loop_music  # noqa: E402

W, H, FPS = 1920, 1080, 30
MARGIN = 1.12  # canvas is this much bigger than the frame: room for the camera to move
XF = 0.35  # crossfade between scenes, s
GAP, TAIL = 0.15, 2.0
FONT = Path(__file__).parent / "fonts" / "Inter.ttf"
MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
# camera moves: (zoom gain, depth dolly, shift x, shift y) over the scene; shift is in px at canvas scale, times (depth - focus)
MOVES = [(0.06, 0.05, 0, 0), (0.03, 0.0, 70, 0), (0.04, 0.02, 0, -45), (0.03, 0.0, -70, 0), (0.07, 0.07, 25, -15), (0.03, 0.0, 0, 45)]


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def dur(p: Path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                     capture_output=True, text=True).stdout)


class Depth:
    def __init__(self) -> None:
        import onnxruntime as ort
        p = Path(os.environ.get("DEPTH_ONNX", "depth.onnx"))
        if not p.exists():
            urllib.request.urlretrieve(MODEL_URL, p)
        self.s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])

    def __call__(self, img: Image.Image) -> np.ndarray:
        """Relative inverse depth in [0, 1], 1 = near, at the image's size."""
        x = np.asarray(img.convert("RGB").resize((924, 518), Image.BICUBIC), np.float32) / 255  # sides divisible by 14
        x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
        d = self.s.run(None, {self.s.get_inputs()[0].name: x})[0].reshape(518, 924)
        d = (d - np.percentile(d, 2)) / max(np.percentile(d, 98) - np.percentile(d, 2), 1e-6)
        return cv2.resize(np.clip(d, 0, 1).astype(np.float32), img.size, interpolation=cv2.INTER_CUBIC)


class Shot:
    """One scene: canvas (image at MARGIN x frame size) + smoothed depth; frame(u) renders the camera at u in [0, 1]."""

    def __init__(self, img: Path, depth_png: Path, move: tuple, depth: Depth | None) -> None:
        cw, ch = round(W * MARGIN), round(H * MARGIN)
        src = Image.open(img).convert("RGB")
        s = max(cw / src.width, ch / src.height)
        src = src.resize((round(src.width * s), round(src.height * s)), Image.LANCZOS)
        l, t = (src.width - cw) // 2, (src.height - ch) // 2
        self.canvas = np.asarray(src.crop((l, t, l + cw, t + ch)))
        if not depth_png.exists():
            Image.fromarray((depth(Image.open(img)) * 65535).astype(np.uint16)).save(depth_png)
        d = np.asarray(Image.open(depth_png)).astype(np.float32) / 65535
        d = cv2.resize(d, (round(d.shape[1] * s), round(d.shape[0] * s)))[t:t + ch, l:l + cw]
        # grow the near layer a little, then blur: background stretches at object edges instead of the object tearing
        d = cv2.GaussianBlur(cv2.dilate(d, np.ones((9, 9), np.uint8)), (0, 0), 6)
        self.d = d
        self.focus = float(np.median(d))
        self.move = move
        # sampling maps are computed at half resolution (smooth anyway) and upscaled: ~4x less work per frame
        yy, xx = np.mgrid[0:H // 2, 0:W // 2].astype(np.float32) * 2
        self.px, self.py = xx - W / 2, yy - H / 2
        self.cx, self.cy = cw / 2, ch / 2

    def frame(self, u: float) -> np.ndarray:
        u = float(u)  # a numpy float64 scalar would promote the float32 maps (cv2.remap needs float32)
        e = u * u * (3 - 2 * u) if 0 <= u <= 1 else u  # smoothstep, linear outside (crossfade overlap)
        zg, dolly, sx, sy = self.move
        mx = self.cx + self.px  # first guess: sample depth at the plain zoomed position
        my = self.cy + self.py
        for _ in range(2):  # fixed-point: depth where the pixel actually comes from
            dd = cv2.remap(self.d, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - self.focus
            k = 1 + zg * e + dolly * e * dd
            mx = self.cx + self.px / k + (sx * (e - 0.5)) * dd * 2
            my = self.cy + self.py / k + (sy * (e - 0.5)) * dd * 2
        mx, my = cv2.resize(mx, (W, H)), cv2.resize(my, (W, H))
        return cv2.remap(self.canvas, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_axes([min(32, max(14, size / 3)), weight])
    return f


def caption(text: str) -> tuple | None:
    """Lower third: small tracked capitals over a soft dark gradient. RGBA, frame size."""
    if not text:
        return None
    grad = np.zeros((H, W, 4), np.uint8)
    grad[..., 3] = (np.clip((np.arange(H) - H * 0.68) / (H * 0.32), 0, 1) ** 1.6 * 150).astype(np.uint8)[:, None]
    im = Image.fromarray(grad)
    d = ImageDraw.Draw(im)
    f = font(40, 600)
    t = " ".join(text.upper())  # letter spacing
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((W / 2, H - 92), t, font=f, fill=(0, 0, 0, 200), anchor="mm")
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6)))
    d.text((W / 2, H - 92), t, font=f, fill=(246, 240, 228, 255), anchor="mm")
    d.line((W / 2 - 30, H - 58, W / 2 + 30, H - 58), fill=(232, 170, 90, 255), width=3)
    return layer(np.asarray(im), int(H * 0.68))


def chapter_card(num: int, name: str) -> tuple:
    im = Image.new("RGBA", (W, H), (8, 10, 14, 150))
    d = ImageDraw.Draw(im)
    d.text((W / 2, H / 2 - 70), f"CHAPTER {num}", font=font(30, 500), fill=(232, 170, 90, 255), anchor="mm")
    d.text((W / 2, H / 2 + 10), name, font=font(110, 700), fill=(248, 244, 236, 255), anchor="mm")
    d.line((W / 2 - 60, H / 2 + 95, W / 2 + 60, H / 2 + 95), fill=(232, 170, 90, 255), width=3)
    return layer(np.asarray(im), 0)


def layer(rgba: np.ndarray, y0: int) -> tuple:
    """Overlay kept from row y0 down only (captions touch the bottom third): (y0, rgb uint8, alpha float32 2-D)."""
    return y0, np.ascontiguousarray(rgba[y0:, :, :3]), rgba[y0:, :, 3].astype(np.float32) / 255


def over(base: np.ndarray, lay: tuple | None, a: float) -> np.ndarray:
    if lay is None or a <= 0:
        return base
    y0, rgb, al = lay
    al = al * np.float32(a)
    base[y0:] = cv2.blendLinear(base[y0:], rgb, 1 - al, al)
    return base


def voice_track(vos: list[Path], durs: list[float], dst: Path) -> None:
    sr, parts = 44100, []
    for v, d in zip(vos, durs):
        pcm = np.frombuffer(run(["ffmpeg", "-v", "error", "-i", str(v), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                                capture_output=True).stdout, np.int16)
        seg = np.zeros(int(round(d * sr)), np.int16)
        seg[:min(len(pcm), len(seg))] = pcm[:len(seg)]
        parts.append(seg)
    run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "-", str(dst)],
        input=np.concatenate(parts).tobytes())


def ambient(total: float, dst: Path) -> None:
    """Dark A-minor drone + brown-noise air, slow breathing (same recipe as render_doc.ambient)."""
    tone = "+".join(f"{a}*sin(2*PI*{f}*t)*(0.55+0.45*sin(2*PI*{lfo}*t+{ph}))" for a, f, lfo, ph in
                    [(0.16, 55, 0.05, 0), (0.10, 82.41, 0.07, 1), (0.07, 110, 0.04, 2), (0.05, 130.81, 0.03, 3), (0.035, 164.81, 0.06, 4)])
    run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='{tone}':s=44100:d={total + 3:.2f}",
         "-f", "lavfi", "-i", f"anoisesrc=color=brown:amplitude=0.05:d={total + 3:.2f}:r=44100",
         "-filter_complex", "[0:a]lowpass=f=700,aecho=0.8:0.6:180|420:0.35|0.25[t];[1:a]lowpass=f=350,volume=0.6[n];"
         f"[t][n]amix=inputs=2:normalize=0,afade=t=in:d=2,afade=t=out:st={max(total - 3, 0):.2f}:d=3,pan=stereo|c0=c0|c1=c0",
         "-t", f"{total:.2f}", "-ar", "44100", str(dst)])


def boom(times: list[float], total: float, dst: Path) -> None:
    """Low cinematic hit at every chapter card: sine drop + noise tail."""
    one = dst.with_name("boom.wav")
    run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.9*sin(2*PI*(38+50*exp(-6*t))*t)*exp(-2.2*t)':s=44100:d=2.5",
         "-af", "lowpass=f=300,aecho=0.8:0.5:120:0.3", str(one)], capture_output=True)
    ins = sum((["-i", str(one)] for _ in times), [])
    g = ";".join(f"[{j}:a]adelay={int(t * 1000)}:all=1[b{j}]" for j, t in enumerate(times))
    g += ";" + "".join(f"[b{j}]" for j in range(len(times))) + f"amix=inputs={len(times)}:normalize=0,apad=whole_dur={total:.2f}"
    run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", g, "-t", f"{total:.2f}", "-ar", "44100", "-ac", "2", str(dst)],
        capture_output=True)


def render(script: dict, assets: Path, out: Path, limit: int | None = None) -> dict:
    scenes = script["scenes"][:limit] if limit else script["scenes"]
    n = len(scenes)
    vos = [assets / "vo" / f"l{i:03d}.wav" for i in range(n)]
    durs = [dur(v) + (TAIL if i == n - 1 else script.get("gap", GAP)) for i, v in enumerate(vos)]
    starts = np.concatenate([[0], np.cumsum(durs)])
    total = float(starts[-1])
    chap = {c["scene"]: (k + 1, c["name"]) for k, c in enumerate(script.get("chapters", [])) if c["scene"] < n}
    need = [i for i in range(n) if not (assets / f"depth_{i:02d}.png").exists()]
    depth = Depth() if need else None
    shots: dict[int, Shot] = {}
    caps: dict[int, np.ndarray] = {}
    cards = {i: chapter_card(*c) for i, c in chap.items()}

    def shot(i: int) -> Shot:
        if i not in shots:
            for k in [k for k in shots if k < i - 1]:
                del shots[k], caps[k]
            shots[i] = Shot(assets / f"img_{i:02d}.jpg", assets / f"depth_{i:02d}.png", MOVES[i % len(MOVES)], depth)
            caps[i] = caption(scenes[i].get("cap", ""))
        return shots[i]

    def scene_frame(i: int, t: float) -> np.ndarray:
        lt = t - starts[i]
        f = shot(i).frame(lt / durs[i])
        if i in cards:  # chapter card holds 2.2 s, fades out
            f = over(f, cards[i], float(np.clip((2.6 - lt) / 0.4, 0, 1)))
        ca = float(np.clip((lt - 0.3) / 0.3, 0, 1) * np.clip((durs[i] - lt) / 0.3, 0, 1))
        if i in cards:
            ca *= float(np.clip((lt - 2.6) / 0.3, 0, 1))
        return over(f, caps[i], ca)

    with tempfile.TemporaryDirectory() as tdir:
        tmp = Path(tdir)
        video = tmp / "v.mp4"
        # grade: slight S-curve, warm highlights / teal shadows, vignette, moving grain
        vf = ("curves=r='0/0 0.25/0.22 0.75/0.80 1/1':g='0/0 0.5/0.5 1/0.98':b='0/0.04 0.25/0.27 0.75/0.72 1/0.94',"
              "eq=saturation=1.08:contrast=1.04,vignette=angle=PI/4.5,noise=c0s=7:c0f=t+u")
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                                "-i", "-", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                                str(video)], stdin=subprocess.PIPE)
        frames = int(total * FPS)
        i = 0
        for fi in range(frames):
            t = fi / FPS
            while i < n - 1 and t >= starts[i + 1]:
                i += 1
            f = scene_frame(i, t)
            if i < n - 1 and t > starts[i + 1] - XF:  # crossfade into the next shot
                a = (t - (starts[i + 1] - XF)) / XF
                f = cv2.addWeighted(f, 1 - a, scene_frame(i + 1, t), a, 0)
            if t < 0.6:
                f = (f * (t / 0.6)).astype(np.uint8)
            if t > total - 1.2:
                f = (f * max(total - t, 0) / 1.2).astype(np.uint8)
            enc.stdin.write(f.tobytes())
            if fi % (FPS * 30) == 0:
                print(f"  {t:.0f}/{total:.0f} s", flush=True)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg encode failed")
        vo, drone, arp, hits = tmp / "vo.wav", tmp / "drone.wav", tmp / "arp.wav", tmp / "hits.wav"
        voice_track(vos, durs, vo)
        ambient(total, drone)
        m = MOODS["mystery"]
        loop_music(total, arp, **{**m, "bpm": m["bpm"]})
        bt = [float(starts[i]) for i in cards] or [0.0]
        boom(bt, total, hits)
        run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(vo), "-i", str(drone), "-i", str(arp), "-i", str(hits),
             "-filter_complex",
             "[1:a]aresample=44100,pan=stereo|c0=c0|c1=c0,asplit[v][vk];[2:a]volume=0.55[d];[3:a]volume=0.10[r];"
             "[d][r]amix=inputs=2:normalize=0[bed0];[bed0][vk]sidechaincompress=threshold=0.04:ratio=4:attack=20:release=400[bed];"
             f"[4:a]volume={0.5 if cards else 0}[h];[v][bed][h]amix=inputs=3:normalize=0:duration=first,loudnorm=I=-14:TP=-1.5[a]",
             "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)])
    meta = {**{k: v for k, v in script.items() if k != "scenes"}, "file": str(out), "renderer": "render_cine v1",
            "duration": round(total, 1), "scenes": n,
            "credits": ["images: FLUX.2 klein via Cloudflare Workers AI", "depth: Depth Anything V2 Small (Apache-2.0)", "voice: Gemini TTS"]}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


if __name__ == "__main__":
    a = sys.argv[1:]
    lim = int(a[a.index("--scenes") + 1]) if "--scenes" in a else None
    m = render(json.loads(Path(a[0]).read_text()), Path(a[1]), Path(a[2]), lim)
    print(m["file"], m["duration"], "s")
