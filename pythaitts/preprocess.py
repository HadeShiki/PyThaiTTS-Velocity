# -*- coding: utf-8 -*-
"""Thai text preprocessing for TTS.

Number reading, ๆ expansion, elongation cleanup and phone numbers are shared
with the G2P normalizer, so the rules live in :mod:`pythaitts.thai_text` and
this module only decides the order in which to apply them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

from pythaitts.thai_text import (  # noqa: F401  (re-exported public names)
    THAI_DIGITS,
    THAI_ONES,
    THAI_TENS,
    clean_llm_text,
    collapse_elongation,
    expand_maiyamok,
    normalize_number_formats,
    normalize_phone_numbers,
    number_to_thai,
    thai_numerals_to_arabic,
)

__all__ = [
    "THAI_DIGITS",
    "THAI_ONES",
    "THAI_TENS",
    "num_to_thai",
    "expand_maiyamok",
    "preprocess_text",
    "load_custom_dict",
    "save_custom_dict",
    "update_lexicon",
    "clean_llm_text",
]

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

_IPA_TONES = set("˧˨˩˥˦↓↑→↘↗")
_IPA_CHARS = set("ʔʰ̚ŋɕɔɛɯɤː̯")


def _is_ipa(pron: str) -> bool:
    """Check if a pronunciation string is already an IPA phoneme representation."""
    pron = pron.strip()
    if not pron:
        return False
    if pron.startswith("/") and pron.endswith("/"):
        return True
    if any(c in _IPA_TONES for c in pron):
        return True
    if any(c in _IPA_CHARS for c in pron):
        return True
    return False


def load_custom_dict(
    custom_dict: Optional[Union[Dict[str, str], str, Path, Iterable[Any]]]
) -> Dict[str, str]:
    """
    Load a custom word pronunciation dictionary.

    Supports:
    - Python dict: ``{"word": "pronunciation", ...}``
    - Path or str to a JSON file: ``{"word": "pronunciation", ...}``
    - Path or str to a delimited text file (TSV, CSV, or colon):
      ``word<TAB>pronunciation``, ``word,pronunciation``, or ``word: pronunciation``
    - Iterable of ``(word, pronunciation)`` pairs or tuples.

    :param custom_dict: Custom dictionary data or file path
    :return: Dictionary mapping word to custom pronunciation
    :rtype: Dict[str, str]
    """
    if custom_dict is None:
        return {}
    if isinstance(custom_dict, dict):
        return {str(k).strip(): str(v).strip() for k, v in custom_dict.items() if str(k).strip()}

    if isinstance(custom_dict, (str, Path)):
        p = Path(custom_dict)
        if not p.exists():
            raise FileNotFoundError(f"Custom dictionary file not found: {custom_dict}")
        if p.suffix.lower() == ".json":
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("JSON custom dictionary must contain a key-value object.")
            return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip()}
        else:
            result = {}
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "\t" in line:
                        parts = line.split("\t", 1)
                    elif "," in line:
                        parts = line.split(",", 1)
                    elif ":" in line:
                        parts = line.split(":", 1)
                    else:
                        continue
                    k = parts[0].strip()
                    v = parts[1].strip()
                    if k:
                        result[k] = v
            return result

    if isinstance(custom_dict, Iterable):
        result = {}
        for item in custom_dict:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                k = str(item[0]).strip()
                v = str(item[1]).strip()
                if k:
                    result[k] = v
        return result

    raise TypeError(f"Unsupported custom_dict type: {type(custom_dict).__name__}")


def save_custom_dict(
    custom_dict: Union[Dict[str, str], str, Path, Iterable[Any]], path: Union[str, Path]
) -> Path:
    """Persist a custom dictionary as a JSON lexicon file (UTF-8)."""
    data = load_custom_dict(custom_dict)
    target = Path(path)
    if target.parent and str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def update_lexicon(
    path: Union[str, Path], word: str, pronunciation: str
) -> Dict[str, str]:
    """Add/replace one entry in a JSON lexicon file and return the lexicon."""
    target = Path(path)
    data = load_custom_dict(target) if target.exists() else {}
    data[str(word).strip()] = str(pronunciation).strip()
    save_custom_dict(data, target)
    return data


def num_to_thai(num_str: str) -> str:
    """
    Convert number string to Thai text.
    Supports integers and decimals.

    :param str num_str: Number string to convert (e.g., "123", "1234", "12.5")
    :return: Thai text representation
    :rtype: str

    Examples:
        >>> num_to_thai("0")
        'ศูนย์'
        >>> num_to_thai("123")
        'หนึ่งร้อยยี่สิบสาม'
        >>> num_to_thai("1000")
        'หนึ่งพัน'
    """
    return number_to_thai(str(num_str))


def _apply_custom_dict(
    text: str,
    custom_dict: Optional[Union[Dict[str, str], str, Path, Iterable[Any]]],
) -> str:
    """Replace words using a custom dictionary, skipping IPA pronunciations."""
    if custom_dict is None:
        return text
    replacements = {
        word: pronunciation
        for word, pronunciation in load_custom_dict(custom_dict).items()
        if not _is_ipa(pronunciation)
    }
    if not replacements:
        return text
    pattern = re.compile(
        "|".join(re.escape(word) for word in sorted(replacements, key=len, reverse=True))
    )
    return pattern.sub(lambda match: replacements[match.group(0)], text)


def preprocess_text(
    text: str,
    expand_numbers: bool = True,
    expand_maiyamok_char: bool = True,
    custom_dict: Optional[Union[Dict[str, str], str, Path, Iterable[Any]]] = None,
    clean_llm: bool = False,
) -> str:
    """
    Preprocess Thai text for TTS by converting numbers to text, expanding ๆ,
    and optionally applying custom word pronunciation substitutions.

    :param str text: Input text to preprocess
    :param bool expand_numbers: Whether to convert numbers to Thai text (default: True)
    :param bool expand_maiyamok_char: Whether to expand ๆ character (default: True)
    :param custom_dict: Optional custom word dictionary for custom Thai pronunciation in words
    :param bool clean_llm: Strip Markdown/HTML/URL/emoji decoration first
    :return: Preprocessed text
    :rtype: str

    Examples:
        >>> preprocess_text("ฉันมี 123 บาท")
        'ฉันมี หนึ่งร้อยยี่สิบสาม บาท'
        >>> preprocess_text("ดีๆ")
        'ดีดี'
        >>> preprocess_text("มี 5 คนๆ")
        'มี ห้า คนคน'
        >>> preprocess_text("ไปเพชรบุรี", custom_dict={"เพชรบุรี": "เพ็ดชะบุรี"})
        'ไปเพ็ดชะบุรี'
    """
    if clean_llm:
        text = clean_llm_text(text)
    result = collapse_elongation(text)
    result = _apply_custom_dict(result, custom_dict)

    if expand_maiyamok_char:
        result = expand_maiyamok(result)

    if expand_numbers:
        result = thai_numerals_to_arabic(result)
        result = normalize_phone_numbers(result)
        result = normalize_number_formats(result)
        result = _NUMBER.sub(lambda match: num_to_thai(match.group()), result)

    return result
