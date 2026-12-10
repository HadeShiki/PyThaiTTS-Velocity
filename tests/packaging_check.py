# -*- coding: utf-8 -*-
"""Smoke-test an *installed* PyThaiTTS distribution (wheel or sdist).

This is not part of the unit-test discovery pattern; CI runs it inside a clean
virtual environment after ``pip install`` so that packaging regressions (missing
data files, a broken MANIFEST.in, an import that only works from the source
tree) fail the build instead of waiting for a user to hit them.

Run it from outside the repository, e.g.::

    cd /tmp && /tmp/venv/bin/python /path/to/tests/packaging_check.py
"""
import sys
from pathlib import Path

_FAILURES = []
_REPO_ROOT = Path(__file__).resolve().parent.parent


def check(label, func):
    try:
        func()
    except Exception as exc:  # noqa: BLE001 - report every failure, then exit 1
        _FAILURES.append(f"{label}: {exc!r}")
        print(f"FAIL  {label}: {exc!r}")
    else:
        print(f"ok    {label}")


def import_package():
    import pythaitts

    location = Path(pythaitts.__file__).resolve()
    if location.is_relative_to(_REPO_ROOT):
        raise AssertionError(f"imported the source tree, not the install: {location}")
    print(f"      imported from {location.parent}")


def bundled_data():
    from pythaitts.pretrained.fastthaig2p._data import data_path

    required = ("dict.txt", "ipa.json", "fallback/thdict", "fallback/sylseg.3g")
    missing = [name for name in required if not data_path(*name.split("/")).exists()]
    if missing:
        raise AssertionError(f"missing packaged data: {missing}")
    print(f"      data dir {data_path()}")


def bundled_model():
    from pythaitts.pretrained.makham import paradee_tts

    for path in (paradee_tts._DEFAULT_MODEL_PATH, paradee_tts._DEFAULT_CONFIG_PATH):
        if not path.exists():
            raise AssertionError(f"missing bundled model file: {path}")


def number_normalization():
    from pythaitts.preprocess import num_to_thai, preprocess_text

    cases = {
        "0": "ศูนย์",
        "11": "สิบเอ็ด",
        "123": "หนึ่งร้อยยี่สิบสาม",
        "1000": "หนึ่งพัน",
    }
    for number, expected in cases.items():
        actual = num_to_thai(number)
        if actual != expected:
            raise AssertionError(f"num_to_thai({number!r}) == {actual!r}, want {expected!r}")
    phones = "โทร, ศูนย์ แปด หนึ่ง, สอง สาม สี่, ห้า หก เจ็ด แปด"
    for text in ("โทร 081-234-5678", "โทร 0812345678"):
        actual = preprocess_text(text)
        if actual != phones:
            raise AssertionError(f"preprocess_text({text!r}) == {actual!r}")


def grapheme_to_phoneme():
    from pythaitts.pretrained.fastthaig2p import G2P

    ipa = G2P().convert("สวัสดี")
    if "/" not in ipa:
        raise AssertionError(f"unexpected G2P output: {ipa!r}")


def main():
    for label, func in (
        ("import pythaitts", import_package),
        ("packaged dictionary and IPA data", bundled_data),
        ("bundled Paradee ONNX model", bundled_model),
        ("number and phone normalization", number_normalization),
        ("G2P", grapheme_to_phoneme),
    ):
        check(label, func)

    if _FAILURES:
        print(f"\n{len(_FAILURES)} packaging check(s) failed:")
        for failure in _FAILURES:
            print(f"  - {failure}")
        return 1
    print("\nall packaging checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
