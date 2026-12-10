# -*- coding: utf-8 -*-
"""Shared audio contract helpers.

Every backend must obey the same waveform contract so a caller can swap
backends without changing downstream code:

* ``waveform`` results are 1-D ``numpy.float32`` arrays, mono, in [-1, 1].
* File results are written with :func:`write_wav` at the backend's
  ``sample_rate``.
"""
from __future__ import annotations

import wave
from pathlib import Path
from typing import Union

import numpy as np

from pythaitts._native import float32_to_pcm16 as _native_float32_to_pcm16


def to_waveform(audio) -> np.ndarray:
    """Coerce any backend waveform to float32 mono in [-1, 1].

    Integer samples are scaled by their dtype range, floats are clipped,
    and a leading batch/channel axis of size 1 (or any extra axes) is
    flattened so the result is always 1-D.
    """
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        max_value = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max_value
    else:
        arr = arr.astype(np.float32, copy=False)
    arr = np.clip(arr.reshape(-1), -1.0, 1.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def write_wav(path: Union[str, Path], audio, sample_rate: int) -> Path:
    """Write a float waveform to a 16-bit PCM mono WAV file."""
    path = Path(path)
    samples = to_waveform(audio)
    pcm = _native_float32_to_pcm16(samples.tolist())
    pcm16 = np.asarray(pcm, dtype=np.int16) if pcm is not None else (samples * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return path
