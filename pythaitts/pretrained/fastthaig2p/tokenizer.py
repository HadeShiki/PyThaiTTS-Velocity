"""
## License

Copyright 2026 Charin Polpanumas and Amazon Web Services

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
from __future__ import annotations

import threading
from typing import Iterable, Optional, Union
from pathlib import Path

from pythainlp.tokenize import Tokenizer as _PyThaiTokenizer

from ._data import data_path

DEFAULT_DICT_PATH = data_path("dict.txt")

# Reading the 62k-word dictionary from disk on every G2P() construction is
# wasteful; cache the parsed word set per path (instances copy it).
_BASE_DICT_CACHE: dict = {}


def _load_base_dict(dict_path: Path) -> frozenset:
    key = str(dict_path.resolve())
    cached = _BASE_DICT_CACHE.get(key)
    if cached is None:
        words = set(dict_path.read_text(encoding="utf-8").splitlines())
        words.discard("")
        cached = frozenset(words)
        _BASE_DICT_CACHE[key] = cached
    return cached


class Tokenizer:
    # Rebuilding a pythainlp newmm engine (trie) on every add/remove of
    # custom words is expensive. Engines are cached by the frozenset of
    # custom words, so toggling temporary words (G2P.convert with a
    # per-call custom_dict) reuses the previously built engine.
    _ENGINE_CACHE_LIMIT = 8

    def __init__(
        self,
        dict_path: Path | str = DEFAULT_DICT_PATH,
        custom_dict: Optional[Union[Iterable[str], dict, str, Path]] = None,
    ):
        dict_path = Path(dict_path)
        self._base_dict = set(_load_base_dict(dict_path))
        self._custom_words: set[str] = set()
        self._dict = set(self._base_dict)
        self._engine_cache: dict = {}
        self._engine = None
        self._engine_key = None
        self._engine_lock = threading.Lock()
        if custom_dict:
            self.add_words(custom_dict)
        self._ensure_engine()

    def _ensure_engine(self):
        key = frozenset(self._custom_words)
        if self._engine is not None and self._engine_key == key:
            return self._engine
        with self._engine_lock:
            if self._engine is not None and self._engine_key == key:
                return self._engine
            engine = self._engine_cache.get(key)
            if engine is None:
                engine = _PyThaiTokenizer(
                    custom_dict=self._base_dict | set(key), engine="newmm"
                )
                if len(self._engine_cache) >= self._ENGINE_CACHE_LIMIT:
                    self._engine_cache.pop(next(iter(self._engine_cache)))
                self._engine_cache[key] = engine
            self._engine = engine
            self._engine_key = key
            return engine

    @property
    def vocab(self) -> set[str]:
        return self._dict

    def add_words(self, words: Union[Iterable[str], dict, str, Path]) -> None:
        """Add custom words to the tokenizer vocabulary."""
        if isinstance(words, (str, Path)):
            p = Path(words)
            if p.exists():
                if p.suffix.lower() == ".json":
                    import json

                    loaded = json.loads(p.read_text(encoding="utf-8"))
                    words = loaded.keys() if isinstance(loaded, dict) else loaded
                else:
                    words = [
                        line.split("\t")[0].split(",")[0].split(":")[0].strip()
                        for line in p.read_text(encoding="utf-8").splitlines()
                        if line.strip() and not line.strip().startswith("#")
                    ]
            else:
                words = [str(words)]
        elif isinstance(words, dict):
            words = words.keys()

        for w in words:
            w_str = str(w).strip()
            if w_str:
                self._custom_words.add(w_str)
        self._dict = self._base_dict | self._custom_words
        # Engine rebuild deferred to tokenize()/_ensure_engine (cached).

    def remove_words(self, words: Union[Iterable[str], dict, str]) -> None:
        """Remove custom words from the tokenizer vocabulary."""
        if isinstance(words, str):
            words = [words]
        elif isinstance(words, dict):
            words = words.keys()

        for w in words:
            w_str = str(w).strip()
            self._custom_words.discard(w_str)
        self._dict = self._base_dict | self._custom_words
        # Engine rebuild deferred to tokenize()/_ensure_engine (cached).

    def tokenize(self, text: str) -> list[str]:
        return self._ensure_engine().word_tokenize(text)
