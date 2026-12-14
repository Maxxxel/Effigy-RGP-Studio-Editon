"""Offline boot sounds and animation cues. 48 kHz mono PCM is suitable for spatial playback."""

import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

RATE = 48_000
SURFACES = ("stone", "wood", "grass")


def sample(surface: str, variation: int) -> np.ndarray:
    """One original heel-to-toe impact, with resonant wood or a rustling surface layer."""
    rng = np.random.default_rng(503 + variation)
    t = np.arange(int(0.44 * RATE)) / RATE
    pitch = rng.uniform(0.91, 1.09)

    def band(lo, hi):
        filt = butter(2, (lo, hi), btype="bandpass", fs=RATE, output="sos")
        noise = sosfilt(filt, rng.standard_normal(len(t)))
        return noise / max(noise.std(), 1e-6)

    def pulse(start, attack, decay):
        x = np.maximum(0, t - start)
        return (1 - np.exp(-x / attack)) * np.exp(-x / decay)

    # The sole flexes between initial heel contact and the ball of the foot.
    toe = rng.uniform(0.047, 0.086)
    body = band(65, 240)
    tap = band(390, 2200)
    grit = band(2100, 9100)
    y = np.zeros_like(t)
    for start, strength in [(0.0, 1.0), (toe, 0.63)]:
        x = t - start
        thump = np.sin(2 * np.pi * pitch * (81 * x + 0.7 * (1 - np.exp(-45 * x))))
        y += strength * (0.48 * body + thump) * pulse(start, 0.002, 0.047)
        if surface == "grass":
            y += strength * (0.38 * grit + 0.23 * tap) * pulse(start, 0.014, 0.066)
            for _ in range(30):
                y += 0.34 * grit * pulse(start + rng.uniform(0, 0.118), 0.0009, 0.004)
        else:
            y += strength * (tap + 0.65 * grit) * pulse(start, 0.00045, 0.010)
            modes = (162, 341, 537, 934) if surface == "wood" else (340, 795, 1670, 2840)
            for i, frequency in enumerate(modes):
                tone = np.sin(2 * np.pi * pitch * frequency * x)
                decay = (0.095 if surface == "wood" else 0.024) / (1 + i * 0.5)
                y += strength * 0.52 * tone * pulse(start, 0.0006, decay) / (1 + i)
    y += 0.095 * (grit + tap) * pulse(toe + 0.01, 0.014, 0.042)
    y[-960:] *= np.linspace(1, 0, 960)
    return (y * (0.77 / np.max(np.abs(y)))).astype(np.float32)


def write_wav(path: Path, signal: np.ndarray):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(signal, -1, 1) * 32767).round().astype("<i2").tobytes())


def export(src: Path, out: Path, surface: str) -> tuple[list[str], str]:
    """Cues are seconds from clip start. Never use imported animation names as paths."""
    from steps._foley import contacts

    clips = contacts(src)
    files = []
    bank = [sample(surface, variant) for variant in range(4)]
    for i, signal in enumerate(bank):
        files.append(f"foot_{surface}_{i + 1}.wav")
        write_wav(out / files[-1], signal)

    tracks = mix_clips(clips, out, "footsteps", files, bank)
    files.extend(tracks)
    mixed = len(tracks)
    manifest = {"surface": surface, "time_unit": "seconds", "sample_rate": RATE, "clips": clips}
    (out / "footsteps.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    hits = sum(len(clip["events"]) for clip in clips)
    note = f"{hits} foot contacts in {len(clips)} clips. {mixed} timed WAV tracks. "
    note += (
        "Use the JSON events or the matching WAV track in your engine."
        if hits
        else "No clear foot contacts. Four standalone step sounds are included."
    )
    skipped = sum(bool(c.get("message")) for c in clips)
    if skipped:
        note += f" Skipped {skipped} unsupported clips. See footsteps.json."
    return [*files, "footsteps.json"], note


def mix_clips(clips, out, prefix, samples_by_name, bank):
    """Add reusable cue file names and render bounded, clip-length preview tracks."""
    tracks = []
    # Keep long clips as events only so an imported timeline cannot exhaust the laptop.
    remaining = 300 * RATE
    for i, clip in enumerate(clips):
        if not clip["events"]:
            continue
        duration = clip["duration"]
        samples = round(duration * RATE) if 0 < duration <= 60 else 0
        mix = np.zeros(samples, np.float32) if 0 < samples <= remaining else None
        for j, event in enumerate(clip["events"]):
            variant = (j + i) % len(bank)
            event["file"] = samples_by_name[variant]
            if mix is not None:
                start = min(max(round(event["time"] * RATE), 0), samples)
                signal = bank[variant][: samples - start]
                mix[start : start + len(signal)] += signal
        if mix is not None:
            mix[-240:] *= np.linspace(1, 0, min(len(mix), 240))
            mix /= max(1, float(np.max(np.abs(mix))) / 0.95)
            clip["mix"] = f"{prefix}_clip_{i + 1:03}.wav"
            write_wav(out / clip["mix"], mix)
            tracks.append(clip["mix"])
            remaining -= samples
    return tracks
