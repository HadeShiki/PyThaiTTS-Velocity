# -*- coding: utf-8 -*-
"""
PyThaiTTS
"""
__version__ = "1.0.0"

from dataclasses import dataclass, field
from typing import Union, Iterable, Iterator, Optional, Dict, Any, List
from pathlib import Path

from pythaitts.audio import to_waveform, write_wav
from pythaitts.preprocess import (
    clean_llm_text,
    preprocess_text,
    num_to_thai,
    expand_maiyamok,
    load_custom_dict,
    save_custom_dict,
)
from pythaitts.ssml import is_ssml, parse_ssml, strip_ssml
from pythaitts.pretrained.fastthaig2p.en_g2p import (
    EnglishG2P,
    en_g2p,
    en_ipa_to_thai_ipa,
    en_to_ipa,
)
from pythaitts.realtime import (
    RealtimeTTS,
    FastThaiG2PEngine,
    PyThaiTTSEngine,
    RealtimeTTSEngine,
    chunk_text,
    stream_text_to_chunks,
)


def __getattr__(name):
    # MakHam backends pull in onnxruntime/huggingface_hub; load them lazily so
    # ``import pythaitts`` stays usable for text-only callers.
    if name in ("MakHamTTS", "MakHamTTSParadee"):
        from pythaitts.pretrained.makham import MakHamTTS, MakHamTTSParadee

        return {"MakHamTTS": MakHamTTS, "MakHamTTSParadee": MakHamTTSParadee}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class TTSConfig:
    """Declarative configuration for :class:`TTS`.

    Explicit ``TTS(...)`` arguments take precedence over these fields.
    ``model_path``/``voicepack_path``/``config_path`` are only forwarded to
    backends that accept them when set.
    """

    pretrained: str = "fastthaig2p"
    mode: str = "last_checkpoint"
    version: str = "1.0"
    device: str = "cpu"
    custom_dict: Optional[Any] = None
    model_path: Optional[str] = None
    voicepack_path: Optional[str] = None
    config_path: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


_KOKORO_BACKENDS = ("fastthaig2p", "FastThaiG2P", "makham", "MakHamTTS", "makham_paradee", "MakHamTTS_paradee")

_BACKEND_SAMPLE_RATES = {
    "fastthaig2p": 24000,
    "FastThaiG2P": 24000,
    "makham": 24000,
    "MakHamTTS": 24000,
    "makham_paradee": 24000,
    "MakHamTTS_paradee": 24000,
    "lunarlist_onnx": 22050,
    "lunarlist": 22050,
    "vachana": 22050,
    "khanomtan": 16000,
}

_BACKEND_VOICES = {
    "fastthaig2p": ["thai_som"],
    "FastThaiG2P": ["thai_som"],
    "makham": ["newvoice_female", "newvoice_male"],
    "MakHamTTS": ["newvoice_female", "newvoice_male"],
    "makham_paradee": [],
    "MakHamTTS_paradee": [],
    "lunarlist_onnx": [],
    "lunarlist": [],
    "vachana": ["th_f_1", "th_m_1", "th_f_2", "th_m_2"],
    "khanomtan": ["Linda"],
}


class TTS:
    def __init__(
        self,
        pretrained: Optional[str] = None,
        mode: Optional[str] = None,
        version: Optional[str] = None,
        device: Optional[str] = None,
        custom_dict: Optional[Union[Dict[str, str], str, Path, Iterable[Any]]] = None,
        config: Optional[TTSConfig] = None,
        **kwargs,
    ) -> None:
        """
        :param str pretrained: TTS pretrained (fastthaig2p, makham, makham_paradee, lunarlist_onnx, khanomtan, lunarlist, vachana)
        :param str mode: pretrained mode (fastthaig2p, makham, makham_paradee, lunarlist_onnx, and vachana don't support)
        :param str version: model version (default is 1.0 or 1.1)
        :param str device: device for running model. (fastthaig2p, makham, makham_paradee, lunarlist_onnx, and vachana support CPU only.)
        :param custom_dict: Optional custom word dictionary for custom Thai pronunciation in words

        **Options for mode**
            * *last_checkpoint* (default) - last checkpoint of model
            * *best_model* - Best model (best loss)
        
        You can see more about khanomtan tts at `https://github.com/wannaphong/KhanomTan-TTS-v1.0 <https://github.com/wannaphong/KhanomTan-TTS-v1.0>`_
        and `https://github.com/wannaphong/KhanomTan-TTS-v1.1 <https://github.com/wannaphong/KhanomTan-TTS-v1.1>`_
        If you want to use khanomtan tts, you must to install coqui-tts before use the model by pip install coqui-tts.
        
        For lunarlist tts model, you must to install nemo before use the model by pip install nemo_toolkit['tts'].
        You can see more about lunarlist tts at `https://link.medium.com/OpPjQis6wBb <https://link.medium.com/OpPjQis6wBb>`_

        For lunarlist_onnx tts model, \
        You can see more about lunarlist tts at `https://github.com/PyThaiNLP/thaitts-onnx <https://github.com/PyThaiNLP/thaitts-onnx>`_

        For vachana tts model, you must install vachanatts before using the model by pip install vachanatts.
        You can see more about vachana tts at `https://github.com/VYNCX/VachanaTTS2 <https://github.com/VYNCX/VachanaTTS2>`_

        For fastthaig2p tts model, \
        You can see more about fastthaig2p at `https://github.com/awslabs/FastThaiG2P <https://github.com/awslabs/FastThaiG2P>`_

        For makham and makham_paradee tts models, \
        You can see more about MakHamTTS at `https://huggingface.co/pythainlp/MakHamTTS <https://huggingface.co/pythainlp/MakHamTTS>`_
        """
        cfg = config or TTSConfig()
        merged_extra = dict(cfg.extra or {})
        merged_extra.update(kwargs)
        for key in ("model_path", "voicepack_path", "config_path"):
            value = getattr(cfg, key, None)
            if value is not None and key not in merged_extra:
                merged_extra[key] = value
        kwargs = merged_extra

        self.config = TTSConfig(
            pretrained=pretrained or cfg.pretrained,
            mode=mode or cfg.mode,
            version=version or cfg.version,
            device=device or cfg.device,
            custom_dict=custom_dict if custom_dict is not None else cfg.custom_dict,
            model_path=cfg.model_path,
            voicepack_path=cfg.voicepack_path,
            config_path=cfg.config_path,
            extra=dict(kwargs),
        )
        self.pretrained = self.config.pretrained
        self.mode = self.config.mode
        self.device = self.config.device
        self.custom_dict = self.config.custom_dict
        version = self.config.version
        if self.custom_dict is not None:
            kwargs["custom_dict"] = self.custom_dict
        self.load_pretrained(version=version, **kwargs)

    @property
    def sample_rate(self) -> int:
        """Sample rate (Hz) of waveform/file output for the loaded backend."""
        rate = getattr(getattr(self, "model", None), "sample_rate", None)
        if isinstance(rate, (int, float)) and not isinstance(rate, bool) and rate > 0:
            return int(rate)
        return int(_BACKEND_SAMPLE_RATES.get(self.pretrained, 24000))

    def voices(self) -> List[str]:
        """Voice/speaker names supported by the loaded backend ([] = fixed voice)."""
        declared = getattr(getattr(self, "model", None), "SUPPORTED_VOICES", None)
        if isinstance(declared, (list, tuple)) and declared:
            return list(declared)
        return list(_BACKEND_VOICES.get(self.pretrained, []))

    @property
    def supported_voices(self) -> List[str]:
        return self.voices()

    def load_pretrained(self, version="1.0", **kwargs):
        """
        Load pretrained
        """
        if self.pretrained == "lunarlist_onnx":
            from pythaitts.pretrained.lunarlist_onnx import LunarlistONNX
            session_kwargs = {
                key: kwargs[key]
                for key in ("providers", "intra_op_threads", "inter_op_threads", "graph_optimization_level")
                if key in kwargs
            }
            self.model = LunarlistONNX(**session_kwargs)
        elif self.pretrained == "khanomtan":
            from pythaitts.pretrained.khanomtan_tts import KhanomTan
            self.model = KhanomTan(mode=self.mode, version=version)
        elif self.pretrained == "lunarlist":
            from pythaitts.pretrained.lunarlist_model import LunarlistModel
            self.model = LunarlistModel(mode=self.mode, device=self.device)
        elif self.pretrained == "vachana":
            from pythaitts.pretrained.vachana_tts import VachanaTTS
            self.model = VachanaTTS()
        elif self.pretrained in ("fastthaig2p", "FastThaiG2P"):
            from pythaitts.pretrained.fastthaig2p import FastThaiG2P
            self.model = FastThaiG2P(device=self.device, **kwargs)
        elif self.pretrained in ("makham", "MakHamTTS"):
            from pythaitts.pretrained.makham import MakHamTTS
            self.model = MakHamTTS(**kwargs)
        elif self.pretrained in ("makham_paradee", "MakHamTTS_paradee"):
            from pythaitts.pretrained.makham import MakHamTTSParadee
            self.model = MakHamTTSParadee(**kwargs)
        else:
            raise NotImplementedError(
                "PyThaiTTS doesn't support %s pretrained." % self.pretrained
            )

    def add_custom_dict(
        self, custom_dict: Union[Dict[str, str], str, Path, Iterable[Any]]
    ) -> None:
        """Add custom word pronunciations to the TTS model."""
        loaded = load_custom_dict(custom_dict)
        if self.custom_dict is None:
            self.custom_dict = {}
        elif isinstance(self.custom_dict, (str, Path)):
            self.custom_dict = load_custom_dict(self.custom_dict)
        elif not isinstance(self.custom_dict, dict):
            self.custom_dict = load_custom_dict(self.custom_dict)
        self.custom_dict.update(loaded)
        if hasattr(self.model, "add_custom_dict"):
            self.model.add_custom_dict(loaded)

    def set_custom_dict(
        self, custom_dict: Union[Dict[str, str], str, Path, Iterable[Any]]
    ) -> None:
        """Replace custom word pronunciations with new dictionary."""
        self.custom_dict = custom_dict
        if hasattr(self.model, "set_custom_dict"):
            self.model.set_custom_dict(custom_dict)

    def save_custom_dict(self, path) -> Path:
        """Persist the current custom dictionary to a JSON lexicon file."""
        data = load_custom_dict(self.custom_dict) if self.custom_dict is not None else {}
        return save_custom_dict(data, path)

    def add_custom_word(self, word: str, pronunciation: str, lexicon_path=None):
        """Add one pronunciation to the custom dictionary (optionally persisted)."""
        if not isinstance(self.custom_dict, dict):
            self.custom_dict = (
                load_custom_dict(self.custom_dict) if self.custom_dict is not None else {}
            )
        entry = {str(word).strip(): str(pronunciation).strip()}
        self.custom_dict.update(entry)
        if hasattr(self.model, "add_custom_dict"):
            self.model.add_custom_dict(entry)
        if lexicon_path is not None:
            target = Path(lexicon_path)
            merged = load_custom_dict(target) if target.exists() else {}
            merged.update(self.custom_dict)
            save_custom_dict(merged, target)
        return self.custom_dict

    def _map_speaker(self, speaker_idx):
        if self.pretrained in ("fastthaig2p", "FastThaiG2P"):
            if speaker_idx in ("Linda", "newvoice_female", None):
                return "thai_som"
        elif self.pretrained in ("makham", "MakHamTTS"):
            if speaker_idx in ("Linda", "thai_som", None):
                return "newvoice_female"
        elif self.pretrained == "vachana":
            if speaker_idx in ("thai_som", "Linda", "newvoice_female", None):
                return "th_f_1"
        elif self.pretrained not in _KOKORO_BACKENDS + ("lunarlist", "lunarlist_onnx", "vachana"):
            if speaker_idx in ("thai_som", "newvoice_female", None):
                return "Linda"
        return speaker_idx

    def _exceeds_phoneme_limit(self, text, custom_dict) -> bool:
        """True when a Kokoro backend would reject ``text`` as too long."""
        if self.pretrained not in _KOKORO_BACKENDS or not hasattr(self.model, "_text_to_phonemes"):
            return False
        try:
            limit = int(getattr(self.model, "MAX_PHONEMES", 510))
            phonemes = self.model._text_to_phonemes(text, custom_dict=custom_dict)
            return len(phonemes) > limit
        except Exception:
            return False

    def _tts_chunked(self, text, speaker_idx, return_type, filename, custom_dict, kwargs):
        """Synthesize over-long Kokoro input in chunks and join the audio."""
        from pythaitts.realtime import chunk_text, crossfade_audio

        chunks = chunk_text(
            text,
            max_phonemes=400,
            preprocess=False,
            g2p_converter=lambda t: self.model._text_to_phonemes(t, custom_dict=custom_dict),
            custom_dict=custom_dict,
        )
        if not chunks:
            chunks = [text]
        speaker_idx = self._map_speaker(speaker_idx)
        call_kwargs = dict(kwargs)
        if custom_dict is not None:
            call_kwargs["custom_dict"] = custom_dict

        joined = None
        for chunk in chunks:
            audio = to_waveform(
                self.model(
                    text=chunk,
                    speaker_idx=speaker_idx,
                    return_type="waveform",
                    filename=None,
                    **call_kwargs,
                )
            )
            if audio.size == 0:
                continue
            if joined is None:
                joined = audio
            else:
                joined = crossfade_audio(joined, audio, 10.0, self.sample_rate)
        if joined is None:
            joined = to_waveform([])

        if return_type == "waveform":
            return joined
        if filename is None:
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
                filename = fp.name
        write_wav(filename, joined, self.sample_rate)
        return str(filename)

    def _tts_ssml(
        self,
        text,
        speaker_idx,
        language_idx,
        return_type,
        filename,
        preprocess,
        clean_llm,
        custom_dict,
        kwargs,
    ):
        """Synthesize SSML-lite: per-segment speed/gain plus real silence breaks."""
        import numpy as np

        from pythaitts.realtime import crossfade_audio

        segments = [seg for seg in parse_ssml(text) if seg.text]
        base_speed = kwargs.get("speed")
        joined = None

        def _append(audio, with_crossfade):
            nonlocal joined
            if audio is None or len(audio) == 0:
                return
            if joined is None:
                joined = audio
            elif with_crossfade:
                joined = crossfade_audio(joined, audio, 5.0, self.sample_rate)
            else:
                joined = np.concatenate([joined, audio])

        for segment in segments:
            segment_kwargs = dict(kwargs)
            if segment.speed != 1.0:
                segment_kwargs["speed"] = (
                    float(base_speed) if base_speed else 1.0
                ) * segment.speed
            audio = to_waveform(
                self.tts(
                    segment.text,
                    speaker_idx=speaker_idx,
                    language_idx=language_idx,
                    return_type="waveform",
                    filename=None,
                    preprocess=preprocess,
                    custom_dict=custom_dict,
                    ssml=False,
                    clean_llm=clean_llm,
                    **segment_kwargs,
                )
            )
            if segment.gain_db:
                audio = to_waveform(audio * (10.0 ** (segment.gain_db / 20.0)))
            if segment.pause_before_ms > 0 and joined is not None:
                silence = np.zeros(
                    int(round(self.sample_rate * segment.pause_before_ms / 1000.0)),
                    dtype=np.float32,
                )
                _append(silence, with_crossfade=False)
                _append(audio, with_crossfade=False)
            else:
                _append(audio, with_crossfade=True)

        if joined is None:
            joined = to_waveform([])
        if return_type == "waveform":
            return joined
        if filename is None:
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
                filename = fp.name
        write_wav(filename, joined, self.sample_rate)
        return str(filename)

    def tts(
        self,
        text: str,
        speaker_idx: str = "thai_som",
        language_idx: str = "th-th",
        return_type: str = "file",
        filename: str = None,
        preprocess: bool = True,
        custom_dict: Optional[Union[Dict[str, str], str, Path, Iterable[Any]]] = None,
        ssml: bool = True,
        clean_llm: bool = True,
        **kwargs,
    ):
        """
        speech synthesis

        :param str text: text
        :param str speaker_idx: speaker (default is thai_som for fastthaig2p, Linda for khanomtan, th_f_1 for vachana)
        :param str language_idx: language (default is th-th)
        :param str return_type: return type (default is file)
        :param str filename: path filename for save wav file if return_type is file.
        :param bool preprocess: whether to preprocess text (convert numbers to Thai text and expand ๆ). Default is True.
        :param custom_dict: Optional custom word dictionary for custom Thai pronunciation in words
        :param bool ssml: Interpret SSML-lite markup (break/prosody); False flattens tags to plain text
        :param bool clean_llm: Strip Markdown/HTML/URL/emoji decoration during preprocessing
        :param kwargs: Additional parameters passed to the underlying model.
        """
        effective_custom_dict = (
            custom_dict if custom_dict is not None else getattr(self, "custom_dict", None)
        )

        if is_ssml(text):
            if ssml:
                return self._tts_ssml(
                    text,
                    speaker_idx=speaker_idx,
                    language_idx=language_idx,
                    return_type=return_type,
                    filename=filename,
                    preprocess=preprocess,
                    clean_llm=clean_llm,
                    custom_dict=effective_custom_dict,
                    kwargs=kwargs,
                )
            text = strip_ssml(text)

        # Preprocess text if requested
        if preprocess:
            from pythaitts.preprocess import preprocess_text

            if self.pretrained not in ("fastthaig2p", "FastThaiG2P") and effective_custom_dict:
                text = preprocess_text(text, custom_dict=effective_custom_dict, clean_llm=clean_llm)
            else:
                text = preprocess_text(text, clean_llm=clean_llm)
        elif self.pretrained not in ("fastthaig2p", "FastThaiG2P") and effective_custom_dict:
            from pythaitts.preprocess import preprocess_text

            text = preprocess_text(
                text,
                expand_numbers=False,
                expand_maiyamok_char=False,
                custom_dict=effective_custom_dict,
                clean_llm=clean_llm,
            )
        
        if self._exceeds_phoneme_limit(text, effective_custom_dict):
            return self._tts_chunked(
                text,
                speaker_idx,
                return_type,
                filename,
                effective_custom_dict,
                kwargs,
            )

        if self.pretrained == "lunarlist" or self.pretrained == "lunarlist_onnx":
            result = self.model(text=text, return_type=return_type, filename=filename)
        elif self.pretrained == "vachana":
            result = self.model(
                text=text,
                speaker_idx=self._map_speaker(speaker_idx),
                return_type=return_type,
                filename=filename,
                **kwargs,
            )
        elif self.pretrained in ("fastthaig2p", "FastThaiG2P", "makham", "MakHamTTS"):
            call_kwargs = dict(kwargs)
            if effective_custom_dict is not None:
                call_kwargs["custom_dict"] = effective_custom_dict
            result = self.model(
                text=text,
                speaker_idx=self._map_speaker(speaker_idx),
                return_type=return_type,
                filename=filename,
                **call_kwargs,
            )
        elif self.pretrained in ("makham_paradee", "MakHamTTS_paradee"):
            call_kwargs = dict(kwargs)
            if effective_custom_dict is not None:
                call_kwargs["custom_dict"] = effective_custom_dict
            result = self.model(
                text=text,
                speaker_idx=speaker_idx,
                return_type=return_type,
                filename=filename,
                **call_kwargs,
            )
        else:
            result = self.model(
                text=text,
                speaker_idx=self._map_speaker(speaker_idx),
                language_idx=language_idx,
                return_type=return_type,
                filename=filename,
            )

        if return_type == "waveform":
            return to_waveform(result)
        return result

    def stream(
        self,
        text: Union[str, Iterable[str]],
        speaker_idx: str = "thai_som",
        return_type: str = "waveform",
        play: bool = False,
        preprocess: bool = True,
        max_phonemes: int = 400,
        custom_dict: Optional[Union[Dict[str, str], str, Path, Iterable[Any]]] = None,
        clean_llm: bool = True,
        **kwargs,
    ):
        """
        Stream speech synthesis in real-time.

        :param Union[str, Iterable[str]] text: Input text or stream of text tokens (e.g. from LLM)
        :param str speaker_idx: Voice to use (default: "thai_som" for fastthaig2p)
        :param str return_type: Return format ("waveform", "bytes", "raw", "file")
        :param bool play: Whether to play audio chunks in real-time to speakers
        :param bool preprocess: Whether to preprocess text (numbers to words, ๆ)
        :param int max_phonemes: Maximum phonemes per synthesized chunk
        :param custom_dict: Optional custom word dictionary for custom Thai pronunciation in words
        :param kwargs: Additional parameters passed to the model
        :return: Generator yielding audio chunks
        """
        effective_custom_dict = (
            custom_dict if custom_dict is not None else getattr(self, "custom_dict", None)
        )
        stream_kwargs = dict(kwargs)
        stream_kwargs.setdefault("clean_llm", clean_llm)

        if self.pretrained in ("fastthaig2p", "FastThaiG2P"):
            if speaker_idx in ("Linda", "newvoice_female", None):
                speaker_idx = "thai_som"
            return self.model.stream(
                text=text,
                speaker_idx=speaker_idx,
                return_type=return_type,
                play=play,
                preprocess=preprocess,
                max_phonemes=max_phonemes,
                custom_dict=effective_custom_dict,
                **stream_kwargs,
            )
        elif self.pretrained in ("makham", "MakHamTTS"):
            if speaker_idx in ("Linda", "thai_som", None):
                speaker_idx = "newvoice_female"
            return self.model.stream(
                text=text,
                speaker_idx=speaker_idx,
                return_type=return_type,
                play=play,
                preprocess=preprocess,
                max_phonemes=max_phonemes,
                custom_dict=effective_custom_dict,
                **stream_kwargs,
            )
        elif self.pretrained in ("makham_paradee", "MakHamTTS_paradee"):
            return self.model.stream(
                text=text,
                speaker_idx=speaker_idx,
                return_type=return_type,
                play=play,
                preprocess=preprocess,
                max_phonemes=max_phonemes,
                custom_dict=effective_custom_dict,
                **stream_kwargs,
            )
        else:
            from pythaitts.realtime import stream_text_to_chunks

            def _gen():
                for chunk in stream_text_to_chunks(
                    text,
                    max_phonemes=max_phonemes,
                    preprocess=preprocess,
                    custom_dict=effective_custom_dict,
                    clean_llm=clean_llm,
                ):
                    yield self.tts(
                        text=chunk,
                        speaker_idx=speaker_idx,
                        return_type=return_type,
                        preprocess=False,
                        custom_dict=effective_custom_dict,
                        clean_llm=False,
                        **kwargs,
                    )

            return _gen()

    tts_stream = stream

    async def atts(self, *args, **kwargs):
        """Async version of :meth:`tts` (runs synthesis in a worker thread)."""
        import asyncio

        return await asyncio.to_thread(self.tts, *args, **kwargs)

    async def astream(self, *args, **kwargs):
        """Async generator version of :meth:`stream`."""
        from pythaitts.realtime import aiter_sync

        async for chunk in aiter_sync(self.stream(*args, **kwargs)):
            yield chunk


__all__ = [
    "TTS",
    "TTSConfig",
    "RealtimeTTS",
    "FastThaiG2PEngine",
    "PyThaiTTSEngine",
    "RealtimeTTSEngine",
    "EnglishG2P",
    "en_g2p",
    "en_to_ipa",
    "en_ipa_to_thai_ipa",
    "MakHamTTS",
    "MakHamTTSParadee",
    "preprocess_text",
    "clean_llm_text",
    "load_custom_dict",
    "save_custom_dict",
    "parse_ssml",
    "is_ssml",
    "strip_ssml",
    "num_to_thai",
    "expand_maiyamok",
    "chunk_text",
    "stream_text_to_chunks",
]
