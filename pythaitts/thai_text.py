# -*- coding: utf-8 -*-
"""Thai text rules shared by the preprocessor and the G2P normalizer.

Reading numbers, expanding ๆ, collapsing dragged-out letters and reading phone
numbers used to be implemented separately in :mod:`pythaitts.preprocess` and in
the FastThaiG2P normalizer. Two copies of one rule meant two places to fix and
two chances to disagree, so they live here instead.

This module is the reference implementation. The C++ accelerator may offer a
faster path for a few of these functions, but its output is checked against
this code.
"""
from __future__ import annotations

import re

from pythainlp.util import expand_maiyamok as _pythainlp_expand_maiyamok

# Indexed by the digit itself, for reading a number digit by digit.
THAI_DIGITS = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
# Indexed by a place multiplier. Index 0 is empty so a missing place needs no
# special case.
THAI_ONES = ["", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
THAI_TENS = [
    "", "สิบ", "ยี่สิบ", "สามสิบ", "สี่สิบ", "ห้าสิบ", "หกสิบ", "เจ็ดสิบ", "แปดสิบ", "เก้าสิบ",
]

THAI_NUMERALS = {
    "๐": "0", "๑": "1", "๒": "2", "๓": "3", "๔": "4",
    "๕": "5", "๖": "6", "๗": "7", "๘": "8", "๙": "9",
}
_THAI_NUMERAL_TABLE = str.maketrans(THAI_NUMERALS)

_PLACES = ((100_000, "แสน"), (10_000, "หมื่น"), (1_000, "พัน"), (100, "ร้อย"))
_MILLION = 1_000_000

# A vowel dragged out for emphasis loses every extra copy; a dragged-out letter
# keeps three so the emphasis stays audible.
_DRAGGED_VOWEL = re.compile(r"([าำิีึืุูเแโใไ])\1{2,}")
_DRAGGED_LETTER = re.compile(r"([ก-ฮA-Za-z])\1{2,}")

_PHONE_NUMBER = re.compile(r"(?<![\d.])(?:0\d{1,3}[-.]\d{3,4}[-.]\d{3,4}|0\d{8,9})(?![\d.])")
_PHONE_AFTER_CALL_WORD = re.compile(rf"(โทร(?:ศัพท์)?)(\s*)({_PHONE_NUMBER.pattern})")

# pythainlp loads its dictionary on first use (~330ms). Pay that at import time
# so the first request containing ๆ is not the one that waits for it.
_pythainlp_expand_maiyamok("ๆ")


def digits_to_thai(digits: str) -> str:
    """Read digits one by one: "08" → "ศูนย์แปด"."""
    return "".join(THAI_DIGITS[int(digit)] for digit in digits)


def integer_to_thai(number: int) -> str:
    """Read an integer: 1234 → "หนึ่งพันสองร้อยสามสิบสี่"."""
    if number < 0:
        return "ลบ" + integer_to_thai(-number)
    if number == 0:
        return "ศูนย์"
    parts = []
    millions = 0
    while number:
        number, group = divmod(number, _MILLION)
        if group:
            parts.append(_read_under_million(group) + "ล้าน" * millions)
        millions += 1
    return "".join(reversed(parts))


def _read_under_million(number: int) -> str:
    """Read 1..999_999: 11 → "สิบเอ็ด", 2500 → "สองพันห้าร้อย"."""
    total = number
    parts = []
    for place, word in _PLACES:
        digit, number = divmod(number, place)
        if digit:
            parts.append(THAI_ONES[digit] + word)
    tens, ones = divmod(number, 10)
    if tens:
        parts.append(THAI_TENS[tens])
    if ones:
        # 11 and 21 end in เอ็ด; a lone 1 is read หนึ่ง.
        parts.append("เอ็ด" if ones == 1 and total > 1 else THAI_ONES[ones])
    return "".join(parts)


def number_to_thai(text: str) -> str:
    """Read a number written as text: "-12.5" → "ลบสิบสองจุดห้า".

    Text that is not a number is returned unchanged.
    """
    integer_part, _, decimal_part = text.strip().partition(".")
    if decimal_part and not decimal_part.isdigit():
        return text
    try:
        value = int(integer_part)
    except ValueError:
        return text
    words = integer_to_thai(value)
    if decimal_part:
        words += "จุด" + digits_to_thai(decimal_part)
    return words


def thai_numerals_to_arabic(text: str) -> str:
    """Rewrite Thai numerals as Arabic digits so one number reader handles both."""
    return text.translate(_THAI_NUMERAL_TABLE)


def collapse_elongation(text: str) -> str:
    """Shorten letters held for emphasis: "ดีีีี" → "ดี", "มากกกก" → "มากกก"."""
    text = _DRAGGED_VOWEL.sub(lambda match: match.group()[0], text)
    return _DRAGGED_LETTER.sub(lambda match: match.group()[0] * 3, text)


def expand_maiyamok(text: str) -> str:
    """Repeat the word in front of ๆ: "ดีๆ" → "ดีดี"."""
    if "ๆ" not in text:
        return text
    return "".join(_pythainlp_expand_maiyamok(text))


def _phone_to_thai(phone: str) -> str:
    """Read a phone number in groups, with commas as pauses."""
    if phone.isdigit():
        split = (3, 6) if len(phone) == 10 else (2, 5)
        parts = [phone[:split[0]], phone[split[0]:split[1]], phone[split[1]:]]
    else:
        parts = re.split(r"[-.]", phone)
    return ", ".join(
        " ".join(THAI_DIGITS[int(digit)] for digit in part) for part in parts
    )


def normalize_phone_numbers(text: str) -> str:
    """Read phone numbers digit by digit, with a pause after a leading โทร."""
    text = _PHONE_AFTER_CALL_WORD.sub(
        lambda match: match.group(1) + ", " + _phone_to_thai(match.group(3)), text
    )
    return _PHONE_NUMBER.sub(lambda match: _phone_to_thai(match.group(0)), text)
