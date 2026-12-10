import os


def native_enabled() -> bool:
    value = os.environ.get("PYTHAITTS_NATIVE", "auto").strip().lower()
    if value in ("0", "false", "off", "python"):
        return False
    if value in ("1", "true", "on", "cpp", "c++"):
        return True
    return True


try:
    import pythaitts._core as _core
except ImportError:
    _core = None


def available() -> bool:
    return native_enabled() and _core is not None


def normalize_text(text: str) -> str:
    if not available():
        return text
    return _core.normalize_text(text)


def ipa_to_kokoro(ipa: str) -> str:
    if not available():
        return ""
    return _core.ipa_to_kokoro(ipa)


def longest_matches(trie, text: str) -> list[str]:
    if trie is None:
        return []
    return trie.longest_matches(text)
