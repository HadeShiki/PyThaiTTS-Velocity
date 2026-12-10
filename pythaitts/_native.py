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
from typing import List, Optional, Sequence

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


def float32_to_pcm16(samples: Sequence[float]) -> Optional[List[int]]:
    """Convert float samples to 16-bit PCM; ``None`` when native code is off."""
    if not available():
        return None
    return _core.float32_to_pcm16(samples)


def crossfade(
    left: Sequence[float], right: Sequence[float], crossfade_samples: int
) -> Optional[List[float]]:
    """Blend two sample buffers; ``None`` when native code is off."""
    if not available():
        return None
    return _core.crossfade(left, right, crossfade_samples)
