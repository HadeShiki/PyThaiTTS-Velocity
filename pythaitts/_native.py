"""Access to the optional C++ accelerator (``pythaitts._core``).

Only audio helpers live in the extension. Text rules and tokenization stay in
Python: a native trie was tested against newmm and segmented some Thai words
differently (``แม่ค้า|ขาย`` instead of ``แม่|ค้าขาย``), which changes the
pronunciation, so it was removed rather than left to drift.

Native audio code is on by default. Set ``PYTHAITTS_NATIVE=0`` to run the pure
Python path.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence, Union

import numpy as np

_FALSY = {"0", "false", "off", "no"}

try:
    import pythaitts._core as _core
except ImportError:  # extension not built — every caller falls back to Python
    _core = None


def native_enabled() -> bool:
    """Return whether the accelerator has been disabled through the environment."""
    return os.environ.get("PYTHAITTS_NATIVE", "").strip().lower() not in _FALSY


def available() -> bool:
    """Return whether accelerated code may be used right now."""
    return native_enabled() and _core is not None


def float32_to_pcm16(samples: Union[Sequence[float], "np.ndarray"]) -> Optional[List[int]]:
    """Convert float samples to 16-bit PCM; ``None`` when native code is off.

    Accepts a numpy array directly (zero Python-float conversion); pybind11
    copies the float buffer in C++.
    """
    if not available():
        return None
    if isinstance(samples, np.ndarray):
        buf = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        return _core.float32_to_pcm16(buf)
    return _core.float32_to_pcm16(list(samples))


def crossfade(
    left: Union[Sequence[float], "np.ndarray"],
    right: Union[Sequence[float], "np.ndarray"],
    crossfade_samples: int,
) -> Optional[List[float]]:
    """Blend two sample buffers; ``None`` when native code is off."""
    if not available():
        return None
    if isinstance(left, np.ndarray):
        left = np.ascontiguousarray(left, dtype=np.float32).reshape(-1)
    if isinstance(right, np.ndarray):
        right = np.ascontiguousarray(right, dtype=np.float32).reshape(-1)
    return _core.crossfade(left, right, crossfade_samples)
