"""Transient local recordings. The export parameters only contain an asset-scoped random id."""

import io
import re
import struct
import time
import uuid
import wave
from pathlib import Path

from server import library
from server.library import ApiError

MAX_BYTES = 44100 * 2 * 10 + 1024


def path(asset_id: str, token: str) -> Path:
    if not isinstance(token, str) or not re.fullmatch("[a-f0-9]{32}", token):
        raise ApiError(400, "bad_params", "Invalid sound reference id.")
    return library.asset_dir(asset_id) / "inbox" / f"sfx-{token}.wav"


def put(asset_id: str, data: bytes) -> dict:
    token = uuid.uuid4().hex
    dest = path(asset_id, token)
    try:
        with wave.open(io.BytesIO(data), "rb") as stream:
            frames = stream.getnframes()
            if (
                len(data) > MAX_BYTES
                or stream.getparams()[:3] != (1, 2, 44100)
                or stream.getcomptype() != "NONE"
                or not 1 <= frames <= 441000
            ):
                raise ValueError
            pcm = stream.readframes(frames)
            if len(pcm) != frames * 2:
                raise ValueError
    except (EOFError, wave.Error, ValueError, struct.error, OverflowError):
        raise ApiError(
            400, "bad_params", "Use up to 10 seconds of 44.1 kHz mono PCM16 WAV."
        ) from None
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Also clear abandoned uploads on the next upload after an interrupted session.
    for old in dest.parent.glob("sfx-*.wav"):
        try:
            if (
                re.fullmatch(r"sfx-[a-f0-9]{32}\.wav", old.name)
                and time.time() - old.stat().st_mtime > 86400
            ):
                old.unlink()
        except OSError:
            pass
    # Strip all metadata and other chunks before staging the recording.
    with dest.open("xb") as f, wave.open(f, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return {"id": token}


def cleanup(job):
    spec = job.params.get("sfx")
    if job.step == "export" and isinstance(spec, dict) and "reference" in spec:
        try:
            path(job.asset_id, spec["reference"]).unlink(missing_ok=True)
        except (ApiError, OSError):
            pass
