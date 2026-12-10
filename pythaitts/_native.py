"""Access to the optional C++ accelerator (``pythaitts._core``).

Every accelerated helper in this package also exists in pure Python. The
extension is **opt-in** through ``PYTHAITTS_NATIVE=1`` while its output is still
being verified against the Python implementation: the C++ normalizer and
tokenizer currently differ from the Python code for elongated vowels, mai yamok
and Latin tokens, so turning them on by default would silently change
synthesis output. Once the two paths are proven equivalent, the default here
can flip to ``True``.
"""
from __future__ import annotations

import os
from typing import Optional

_TRUTHY = {"1", "true", "on", "yes", "cpp", "c++"}


def native_enabled() -> bool:
    """Return whether the accelerator has been explicitly enabled."""
    return os.environ.get("PYTHAITTS_NATIVE", "").strip().lower() in _TRUTHY


try:
    import pythaitts._core as _core
except ImportError:  # extension not built — every caller falls back to Python
    _core = None


def available() -> bool:
    """Return whether accelerated code may be used right now."""
    return native_enabled() and _core is not None


def normalize_text(text: str) -> str:
    """Accelerated text normalization; returns ``text`` unchanged if unavailable."""
    if not available():
        return text
    return _core.normalize_text(text)


def num_to_thai(num: str) -> Optional[str]:
    """Accelerated number reading; ``None`` when the extension is unavailable."""
    if not available():
        return None
    return _core.num_to_thai(num)


def expand_maiyamok(text: str) -> Optional[str]:
    """Accelerated ๆ expansion; ``None`` when the extension is unavailable."""
    if not available():
        return None
    return _core.expand_maiyamok(text)


def ipa_to_kokoro(ipa: str) -> str:
    if not available():
        return ""
    return _core.ipa_to_kokoro(ipa)


def longest_matches(trie, text: str) -> list[str]:
    if trie is None:
        return []
    return trie.longest_matches(text)
