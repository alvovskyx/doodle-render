#!/usr/bin/env python3
"""Hypnotic seamless music loop for shorts: minor arpeggio ostinato + sub pulse + heartbeat + pad.

Am - F - Dm - E (the E major pulls back to Am, so the circle never feels finished).
Tempo is nudged so the clip is a whole number of bars, and every tail (pluck decay, echo) wraps
around to the start: when Reels/Shorts replays the video the music continues without a seam.
Synthesized with numpy: no licence questions.
Moods (MOODS): hypno, bright, mystery, lofi, drive, tension; pick_mood(video_id) chooses one stably.
Usage: music.py <seconds> out.wav [bpm|mood]
"""
from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

SR = 44100
CHORDS = [  # arpeggio tones (MIDI), bass root
    ([57, 60, 64, 69, 72], 45),  # Am
    ([53, 57, 60, 65, 69], 41),  # F
    ([50, 53, 57, 62, 65], 38),  # Dm
    ([52, 56, 59, 64, 68], 40),  # E (G# = leading tone)
]
BRIGHT = [  # D - A - Bm - G (I-V-vi-IV): sunny, for ads
    ([62, 66, 69, 74, 78], 38),
    ([57, 61, 64, 69, 73], 45),
    ([59, 62, 66, 71, 74], 47),
    ([55, 59, 62, 67, 71], 43),
]
PATTERN = [0, 1, 2, 3, 1, 2, 3, 2, 0, 1, 2, 3, 1, 2, 3, 4]  # 16ths per bar
REST = None
# Mood = progression x tempo x timbre x groove; every one keeps the circular seamless loop. Picked per video by seed.
MOODS = {
    "hypno": dict(chords=CHORDS, bpm=100, heart=True),
    "bright": dict(chords=BRIGHT, bpm=112, harm=(1.0, 0.0, 0.45, 0.0, 0.2), decay=0.5, heart=False, kick=True,  # bell over four-on-floor
                   pattern=[0, 2, 4, 2, 1, 3, 4, 3, 0, 2, 4, 2, 1, 3, 4, 3]),
    "mystery": dict(chords=[([60, 63, 67, 72, 75], 48), ([56, 60, 63, 68, 72], 44), ([53, 56, 60, 65, 68], 41), ([55, 59, 62, 67, 71], 43)],
                    bpm=84, harm=(1.0, 0.05, 0.35), decay=0.16, heart=False, hat=True,  # Cm Ab Fm G, sparse marimba
                    pattern=[0, REST, 2, REST, 4, 3, REST, 2, 0, REST, 2, 4, REST, 3, 1, REST]),
    "lofi": dict(chords=[([53, 57, 60, 64, 67], 41), ([52, 55, 59, 62, 66], 40), ([50, 53, 57, 60, 64], 38), ([48, 52, 55, 59, 62], 36)],
                 bpm=82, harm=(1.0, 0.5, 0.2, 0.1), decay=0.38, heart=False, kick=True, hat=True,  # Fmaj7 Em7 Dm7 Cmaj7, e-piano
                 pattern=[0, REST, 2, 3, REST, 1, 4, REST, 0, REST, 3, 2, REST, 4, 1, REST]),
    "drive": dict(chords=[([52, 55, 59, 64, 67], 40), ([48, 52, 55, 60, 64], 36), ([55, 59, 62, 67, 71], 43), ([50, 54, 57, 62, 66], 38)],
                  bpm=124, harm=(1.0, 0.5, 0.33, 0.25, 0.2), decay=0.11, heart=False, kick=True, hat=True),  # Em C G D, saw stabs
    "tension": dict(chords=[([50, 53, 57, 62, 65], 38), ([46, 50, 53, 58, 62], 34), ([43, 46, 50, 55, 58], 43), ([45, 49, 52, 57, 61], 45)],
                    bpm=92, harm=(1.0, 0.2, 0.3), decay=0.09, heart=True, hat=True,  # Dm Bb Gm A, repeated-note ostinato
                    pattern=[0, 0, 3, 0, 0, 2, 0, 4, 0, 0, 3, 0, 1, 0, 2, 0]),
}


def pick_mood(seed: str) -> str:
    """Stable per video id (a rebuild keeps its music), spread evenly over the moods."""
    import zlib
    return sorted(MOODS)[zlib.crc32(seed.encode()) % len(MOODS)]


def hz(m: int) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def add(buf: np.ndarray, start: float, sig: np.ndarray) -> None:
    """Circular add: anything past the end wraps to the beginning (seamless loop)."""
    i = int(start * SR) % len(buf)
    idx = (np.arange(len(sig)) + i) % len(buf)
    np.add.at(buf, idx, sig)


def tone(f: float, dur: float, decay: float, harm=(1.0, 0.3, 0.12)) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    s = sum(a * np.sin(2 * np.pi * f * (k + 1) * t) for k, a in enumerate(harm))
    return s * np.exp(-t / decay) * np.minimum(t / 0.004, 1)


def loop_music(total: float, dst: Path, bpm: float = 96, chords=CHORDS, heart: bool = True, harm=(1.0, 0.3, 0.12),
               decay: float = 0.22, pattern=PATTERN, kick: bool = False, hat: bool = False, transpose: int = 0) -> Path:
    """transpose: semitones (variety knob), shifts every voice, the loop stays seamless."""
    bars = max(1, round(total * bpm / 240))
    bar = total / bars
    n = int(total * SR)
    arp, bass, beat, pad = (np.zeros(n) for _ in range(4))
    rng = np.random.default_rng(3)
    for b in range(bars):
        notes, root = chords[b % len(chords)]
        t0 = b * bar
        for k, p in enumerate(pattern):
            if p is not None:
                add(arp, t0 + k * bar / 16, tone(hz(notes[p] + transpose), 0.7, decay, harm) * (1.0 if k % 4 == 0 else 0.7))
        for q in range(4) if kick else ():  # soft kick on quarters
            t = np.arange(int(0.25 * SR)) / SR
            add(beat, t0 + q * bar / 4, 0.8 * np.sin(2 * np.pi * (45 + 70 * np.exp(-t / 0.025)) * t) * np.exp(-t / 0.11))
        for q in range(8) if hat else ():  # closed hat on off-8ths: highpassed noise blip
            L = int(0.04 * SR)
            hn = np.diff(rng.standard_normal(L + 1)) * np.exp(-np.arange(L) / SR / 0.012)
            add(beat, t0 + (q + 0.5) * bar / 8, 0.12 * hn)
        for k in range(8):  # sub pulse on 8ths, ducked shape = breathing pump
            add(bass, t0 + k * bar / 8, tone(hz(root + transpose), bar / 8, 0.09, (1.0, 0.15)))
        for lub in (0.0, 0.22) if heart else ():  # heartbeat on the downbeat
            t = np.arange(int(0.3 * SR)) / SR
            add(beat, t0 + lub, np.sin(2 * np.pi * (48 + 40 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.09) * (1 if lub == 0 else 0.6))
        t = np.arange(int(bar * 1.3 * SR)) / SR  # pad: slow swell, overlaps the next bar
        env = np.sin(np.pi * np.minimum(t / (bar * 1.3), 1)) ** 2
        add(pad, t0, sum(np.sin(2 * np.pi * hz(m - 12 + transpose) * t) for m in notes[:3]) * env)
    # echo on the arp: dotted-8th delay, circular so tails wrap
    d = int(bar * 3 / 16 * SR)
    arp = arp + 0.45 * np.roll(arp, d) + 0.2 * np.roll(arp, 2 * d)
    left = 0.30 * arp + 0.55 * bass + 0.8 * beat + 0.10 * pad
    right = 0.30 * np.roll(arp, int(0.012 * SR)) + 0.55 * bass + 0.8 * beat + 0.10 * pad  # tiny Haas width
    st = np.stack([left, right], 1)
    st = st / (np.abs(st).max() + 1e-9) * 0.89
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((st * 32767).astype("<i2").tobytes())
    return dst


if __name__ == "__main__":
    arg = sys.argv[3] if len(sys.argv) > 3 else "96"
    out = loop_music(float(sys.argv[1]), Path(sys.argv[2]), **MOODS[arg]) if arg in MOODS else loop_music(float(sys.argv[1]), Path(sys.argv[2]), float(arg))
    with wave.open(str(out)) as w:  # self-check: exact length, so the loop point is the clip end
        assert abs(w.getnframes() - int(float(sys.argv[1]) * SR)) <= 1, w.getnframes()
    print(out)


def whooshes(cuts: list[float], total: float, dst: Path) -> None:
    """Short filtered-noise sweep at every cut: cheap, licence-free transition sound."""
    one = dst.with_name("whoosh.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.6:d=0.35:r=44100",
         "-af", "highpass=f=400,lowpass=f=5000,afade=t=in:d=0.12,afade=t=out:st=0.12:d=0.23,volume=0.5", str(one)], check=True, capture_output=True)
    ins, mix = [], []
    for j, t in enumerate(cuts):
        ins += ["-i", str(one)]
        mix.append(f"[{j}:a]adelay={int(max(t - 0.15, 0) * 1000)}:all=1[w{j}]")
    graph = ";".join(mix) + ";" + "".join(f"[w{j}]" for j in range(len(cuts))) + f"amix=inputs={len(cuts)}:normalize=0,apad=whole_dur={total:.2f}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", graph, "-t", f"{total:.2f}", "-ar", "44100", "-ac", "2", str(dst)], check=True, capture_output=True)
