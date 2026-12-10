# -*- coding: utf-8 -*-
"""Phase 1 API-contract tests: waveform dtype, sample_rate/voices,
per-call speed, long-text chunking, lazy imports, and TTSConfig.
"""
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from pythaitts import TTS, TTSConfig
from pythaitts.audio import to_waveform, write_wav


class TestToWaveform(unittest.TestCase):
    def test_int16_scaled(self):
        out = to_waveform(np.array([32767, -32767, 0], dtype=np.int16))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.ndim, 1)
        np.testing.assert_allclose(out, [1.0, -1.0, 0.0], atol=1e-6)

    def test_int32_scaled(self):
        out = to_waveform(np.array([2**31 - 1], dtype=np.int32))
        self.assertAlmostEqual(float(out[0]), 1.0, places=6)

    def test_float_clipped_and_flattened(self):
        out = to_waveform(np.array([[2.0, -2.0, 0.5]], dtype=np.float64))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (3,))
        np.testing.assert_allclose(out, [1.0, -1.0, 0.5])

    def test_empty(self):
        out = to_waveform([])
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.size, 0)

    def test_write_wav_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.wav"
            write_wav(path, np.array([0.0, 0.5, -0.5], dtype=np.float32), 22050)
            with wave.open(str(path), "rb") as wf:
                self.assertEqual(wf.getframerate(), 22050)
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getnframes(), 3)


class _StubBackend:
    """Minimal backend exposing the Phase 1 contract attributes."""

    sample_rate = 22050
    SUPPORTED_VOICES = ["th_f_1", "th_m_1"]
    MAX_PHONEMES = 510

    def __init__(self):
        self.calls = []

    def __call__(self, text, speaker_idx=None, return_type="file", filename=None, **kwargs):
        self.calls.append(text)
        if return_type == "waveform":
            # Deliberately return int16 to prove the wrapper normalizes it.
            return np.array([32767, 0, -32767], dtype=np.int16)
        return filename


def _wrapper(pretrained, model):
    tts = object.__new__(TTS)
    tts.pretrained = pretrained
    tts.model = model
    tts.custom_dict = None
    return tts


class TestWrapperContract(unittest.TestCase):
    def test_sample_rate_from_backend(self):
        tts = _wrapper("vachana", _StubBackend())
        self.assertEqual(tts.sample_rate, 22050)

    def test_sample_rate_fallback_table(self):
        model = _StubBackend()
        model.sample_rate = None
        tts = _wrapper("makham_paradee", model)
        self.assertEqual(tts.sample_rate, 24000)

    def test_voices_from_backend(self):
        tts = _wrapper("vachana", _StubBackend())
        self.assertEqual(tts.voices(), ["th_f_1", "th_m_1"])
        self.assertEqual(tts.supported_voices, ["th_f_1", "th_m_1"])

    def test_voices_fallback_table(self):
        model = _StubBackend()
        model.SUPPORTED_VOICES = []
        tts = _wrapper("makham", model)
        self.assertEqual(tts.voices(), ["newvoice_female", "newvoice_male"])

    def test_waveform_normalized_by_wrapper(self):
        tts = _wrapper("vachana", _StubBackend())
        out = tts.tts("สวัสดี", return_type="waveform")
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.ndim, 1)
        np.testing.assert_allclose(out, [1.0, 0.0, -1.0], atol=1e-6)


class _LongStubBackend(_StubBackend):
    MAX_PHONEMES = 10
    sample_rate = 24000

    def _text_to_phonemes(self, text, custom_dict=None):
        # Two phonemes per character keeps chunk_text subdivision honest.
        return "p" * (len(text) * 2)

    def __call__(self, text, speaker_idx=None, return_type="waveform", filename=None, **kwargs):
        self.calls.append(text)
        return np.full(1000, 0.1, dtype=np.float32)


class TestAutoChunk(unittest.TestCase):
    def test_long_text_chunked_and_joined(self):
        model = _LongStubBackend()
        tts = _wrapper("fastthaig2p", model)
        text = "สวัสดี" * 60  # 300 chars -> 600 phonemes > limit 10
        out = tts.tts(text, return_type="waveform", preprocess=False)
        self.assertGreater(len(model.calls), 1)
        self.assertEqual(out.dtype, np.float32)
        self.assertGreater(out.size, 1000)

    def test_long_text_file_output(self):
        model = _LongStubBackend()
        tts = _wrapper("fastthaig2p", model)
        text = "สวัสดี" * 60
        with tempfile.TemporaryDirectory() as tmp:
            out_path = tts.tts(
                text,
                return_type="file",
                filename=str(Path(tmp) / "long.wav"),
                preprocess=False,
            )
            self.assertTrue(Path(out_path).exists())
            with wave.open(out_path, "rb") as wf:
                self.assertEqual(wf.getframerate(), 24000)
                self.assertGreater(wf.getnframes(), 1000)


class TestSpeedPerCall(unittest.TestCase):
    def _bare_model(self):
        from pythaitts.pretrained.fastthaig2p import FastThaiG2P

        model = object.__new__(FastThaiG2P)
        model.speed = 1.0
        model._text_to_phonemes = lambda text, custom_dict=None: "abc"
        model._voice = [np.zeros(1, dtype=np.float32)] * 8
        model._onnx = True
        model._vocab = {"a": 1, "b": 2, "c": 3}
        model._session = Mock()
        model._session.run.return_value = (
            np.array([[0.1, 0.2, 0.3]], dtype=np.float32),
            np.array([[1, 1]], dtype=np.int64),
        )
        return model

    def test_generate_speed_does_not_mutate_instance(self):
        import pythaitts.pretrained.fastthaig2p.tts as tts_mod

        model = self._bare_model()
        with patch.object(tts_mod, "_trim_boundary_tokens", lambda a, d: a):
            model.generate("x", speed=1.5)
            used = model._session.run.call_args[0][1]["speed"]
            self.assertAlmostEqual(float(used[0]), 1.5)
            self.assertEqual(model.speed, 1.0)

            model.generate("x")
            used = model._session.run.call_args[0][1]["speed"]
            self.assertAlmostEqual(float(used[0]), 1.0)

    def test_call_forwards_speed_kwarg(self):
        model = self._bare_model()
        model.generate = Mock(return_value=np.zeros(3, dtype=np.float32))
        out = model("x", return_type="waveform", **{"speed": 2.0})
        self.assertEqual(out.dtype, np.float32)
        model.generate.assert_called_once_with("x", custom_dict=None, speed=2.0)
        self.assertEqual(model.speed, 1.0)


class TestLazyImport(unittest.TestCase):
    def test_import_pythaitts_does_not_load_onnxruntime(self):
        code = (
            "import sys, pythaitts\n"
            "assert 'onnxruntime' not in sys.modules, 'onnxruntime eagerly imported'\n"
            "assert 'pythaitts.pretrained.makham.makham_tts' not in sys.modules\n"
            "cls = pythaitts.MakHamTTS\n"
            "assert cls.__name__ == 'MakHamTTS'\n"
            "print('ok')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


class TestTTSConfig(unittest.TestCase):
    @patch("pythaitts.pretrained.fastthaig2p.FastThaiG2P")
    def test_config_defaults_applied(self, mock_cls):
        tts = TTS(config=TTSConfig(device="cpu", custom_dict={"ก": "x"}))
        mock_cls.assert_called_once()
        _, kwargs = mock_cls.call_args
        self.assertEqual(kwargs.get("device"), "cpu")
        self.assertEqual(kwargs.get("custom_dict"), {"ก": "x"})
        self.assertEqual(tts.config.pretrained, "fastthaig2p")
        self.assertEqual(tts.sample_rate, 24000)

    @patch("pythaitts.pretrained.fastthaig2p.FastThaiG2P")
    def test_explicit_args_override_config(self, mock_cls):
        tts = TTS(device="cuda", config=TTSConfig(device="cpu"))
        _, kwargs = mock_cls.call_args
        self.assertEqual(kwargs.get("device"), "cuda")
        self.assertEqual(tts.config.device, "cuda")

    @patch("pythaitts.pretrained.fastthaig2p.FastThaiG2P")
    def test_config_extra_forwarded(self, mock_cls):
        TTS(config=TTSConfig(extra={"model_path": "m.onnx"}))
        _, kwargs = mock_cls.call_args
        self.assertEqual(kwargs.get("model_path"), "m.onnx")


if __name__ == "__main__":
    unittest.main()
