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
from typing import Optional, Union

import numpy as np

from pythaitts._native import float32_to_pcm16 as _native_float32_to_pcm16


def to_waveform(audio, limiter: str = "clip") -> np.ndarray:
    """Coerce any backend waveform to float32 mono in [-1, 1].

    Integer samples are scaled by their dtype range, floats are clipped,
    and a leading batch/channel axis of size 1 (or any extra axes) is
    flattened so the result is always 1-D.

    ``limiter="soft"`` compresses out-of-range peaks toward ±1 with a
    tanh knee instead of hard-clipping them.
    """
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        max_value = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max_value
    else:
        arr = arr.astype(np.float32, copy=False)
    arr = arr.reshape(-1)
    if limiter == "soft":
        arr = soft_limit(arr, ceiling=0.999)
    else:
        arr = np.clip(arr, -1.0, 1.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def float32_to_pcm16_array(audio) -> np.ndarray:
    """Convert a float waveform to an int16 PCM array (native buffer path)."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = _native_float32_to_pcm16(clipped)
    if pcm is not None:
        return np.asarray(pcm, dtype=np.int16)
    return (clipped * 32767).astype(np.int16)


def soft_limit(audio, ceiling: float = 0.99) -> np.ndarray:
    """Soft limiter: samples within ``ceiling`` pass through unchanged;
    peaks above it are compressed with a tanh knee approaching ±1.0
    instead of being hard-clipped."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    ceiling = float(min(max(ceiling, 0.0), 1.0))
    magnitude = np.abs(arr)
    over = magnitude > ceiling
    if not np.any(over):
        return np.ascontiguousarray(arr, dtype=np.float32)
    headroom = max(1.0 - ceiling, 1e-6)
    compressed = ceiling + (1.0 - ceiling) * np.tanh((magnitude[over] - ceiling) / headroom)
    out = arr.copy()
    out[over] = np.sign(arr[over]) * compressed
    return np.ascontiguousarray(out, dtype=np.float32)


def measure_audio(audio) -> dict:
    """Peak/RMS level measurements (linear and dBFS) for a waveform."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return {"peak": 0.0, "rms": 0.0, "peak_dbfs": float("-inf"), "rms_dbfs": float("-inf")}
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    return {
        "peak": peak,
        "rms": rms,
        "peak_dbfs": 20.0 * np.log10(peak) if peak > 0 else float("-inf"),
        "rms_dbfs": 20.0 * np.log10(rms) if rms > 0 else float("-inf"),
    }


def normalize_loudness(
    audio, target_rms_dbfs: float = -16.0, ceiling: float = 0.99
) -> np.ndarray:
    """Gain audio toward a target RMS level, then soft-limit peaks.

    Silence (RMS 0) is returned unchanged.
    """
    arr = to_waveform(audio)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms <= 0:
        return arr
    gain = (10.0 ** (target_rms_dbfs / 20.0)) / rms
    return soft_limit(arr * np.float32(gain), ceiling=ceiling)


def resample(audio, source_rate: int, target_rate: int) -> np.ndarray:
    """Linear-interpolation resampling to ``target_rate`` (mono float32).

    Adequate for delivery-rate conversion (e.g. 24 kHz → 16 kHz telephony);
    not a mastering-grade sinc resampler.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    source_rate = int(source_rate)
    target_rate = int(target_rate)
    if arr.size == 0 or source_rate == target_rate or source_rate <= 0 or target_rate <= 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    out_len = max(1, int(round(arr.size * target_rate / source_rate)))
    positions = np.linspace(0.0, arr.size - 1, out_len)
    return np.interp(positions, np.arange(arr.size), arr).astype(np.float32)


def write_wav(
    path: Union[str, Path],
    audio,
    sample_rate: int,
    target_sample_rate: Optional[int] = None,
) -> Path:
    """Write a float waveform to a 16-bit PCM mono WAV file.

    When ``target_sample_rate`` differs from ``sample_rate`` the audio is
    resampled first and the file is written at the target rate.
    """
    path = Path(path)
    samples = to_waveform(audio)
    out_rate = int(sample_rate)
    if target_sample_rate and int(target_sample_rate) != out_rate:
        samples = resample(samples, out_rate, int(target_sample_rate))
        out_rate = int(target_sample_rate)
    pcm16 = float32_to_pcm16_array(samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(out_rate)
        wf.writeframes(pcm16.tobytes())
    return path
