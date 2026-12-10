# -*- coding: utf-8 -*-
"""
Unit tests for FastThaiG2P TTS integration
"""
import os
import unittest
import os
import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np

from pythaitts import TTS, EnglishG2P, en_g2p, en_to_ipa, en_ipa_to_thai_ipa
from pythaitts.pretrained.fastthaig2p import G2P, Tokenizer, normalize, ipa_to_kokoro, FastThaiG2P
from pythaitts.pretrained.fastthaig2p.voice_style import (
    VOICE_STYLE_PRESETS,
    apply_voice_style,
    normalize_voice_style,
)


class TestFastThaiG2PComponents(unittest.TestCase):
    """Test individual FastThaiG2P components (Normalizer, Kokoro, Tokenizer, G2P, EnglishG2P)"""

    def test_normalizer_plain_text(self):
        self.assertEqual(normalize("สวัสดีครับ"), "สวัสดีครับ")

    def test_normalizer_numbers(self):
        self.assertEqual(normalize("มี 42 คน"), "มี สี่สิบสอง คน")

    def test_normalizer_decimal(self):
        self.assertEqual(normalize("3.14"), "สามจุดหนึ่งสี่")

    def test_normalizer_mai_yamok(self):
        self.assertEqual(normalize("เด็กๆ"), "เด็กเด็ก")

    def test_normalizer_elongated_thai_vowels(self):
        self.assertEqual(normalize("อ๊าาาาาาา"), "อ๊า")

    def test_normalizer_elongated_thai_consonants(self):
        self.assertEqual(normalize("ยยยยยยยย"), "ยยย")

    def test_normalizer_mixed_laughter(self):
        normalized = normalize("บับบุ๊บบับบุ๊ย ยยยยยยยย บุ๊บ")
        self.assertEqual(normalized, "บับบุ๊บบับบุ๊ย ยยย บุ๊บ")

    def test_voice_style_presets_are_subtle(self):
        for pitch_steps, tilt_db in VOICE_STYLE_PRESETS.values():
            self.assertLessEqual(abs(pitch_steps), 0.75)
            self.assertLessEqual(abs(tilt_db), 0.6)

    def test_voice_style_aliases_and_neutral_identity(self):
        audio = np.linspace(-0.2, 0.2, 64, dtype=np.float32)

        self.assertEqual(normalize_voice_style("ต่ำ"), "low")
        self.assertEqual(normalize_voice_style("แหลม"), "high")
        self.assertIs(apply_voice_style(audio, "ธรรมชาติ"), audio)

    def test_voice_style_uses_optional_pitch_shifter_and_preserves_shape(self):
        audio = np.sin(np.linspace(0, 20, 2400)).astype(np.float32) * 0.2
        effects = SimpleNamespace(
            pitch_shift=Mock(side_effect=lambda y, **kwargs: y.copy())
        )
        fake_librosa = SimpleNamespace(effects=effects)

        with patch.dict(sys.modules, {"librosa": fake_librosa}):
            styled = apply_voice_style(audio, "bright")

        self.assertEqual(styled.shape, audio.shape)
        self.assertTrue(np.isfinite(styled).all())
        effects.pitch_shift.assert_called_once()
        self.assertEqual(effects.pitch_shift.call_args.kwargs["n_steps"], 0.35)

    def test_voice_style_requires_optional_dependency_only_when_used(self):
        audio = np.ones(64, dtype=np.float32) * 0.1
        with patch.dict(sys.modules, {"librosa": None}):
            with self.assertRaisesRegex(ImportError, "voice-style"):
                apply_voice_style(audio, "low")

    @unittest.skipUnless(
        importlib.util.find_spec("librosa") is not None,
        "librosa is an optional dependency",
    )
    def test_high_voice_style_limits_energy_in_silent_gaps(self):
        sample_rate = 24000
        audio = np.zeros(sample_rate * 2, dtype=np.float32)
        active = np.zeros(audio.size, dtype=bool)
        for start_time, end_time, frequency in (
            (0.30, 0.55, 180.0),
            (1.00, 1.25, 220.0),
        ):
            start = int(start_time * sample_rate)
            end = int(end_time * sample_rate)
            time = np.arange(end - start, dtype=np.float32) / sample_rate
            envelope = np.ones_like(time)
            ramp = int(sample_rate * 0.02)
            envelope[:ramp] = np.linspace(0.0, 1.0, ramp)
            envelope[-ramp:] = np.linspace(1.0, 0.0, ramp)
            audio[start:end] = (
                0.2 * envelope * np.sin(2 * np.pi * frequency * time)
            )
            active[start:end] = True

        styled = apply_voice_style(audio, "high", sample_rate)
        active_energy = float(np.sum(styled[active].astype(np.float64) ** 2))
        silence_energy = float(np.sum(styled[~active].astype(np.float64) ** 2))
        silence_to_active_db = 10 * np.log10(
            max(silence_energy, 1e-30) / max(active_energy, 1e-30)
        )

        self.assertEqual(styled.shape, audio.shape)
        self.assertTrue(np.isfinite(styled).all())
        self.assertLess(silence_to_active_db, -40.0)

        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        tone = (0.2 * np.sin(2 * np.pi * 200 * time)).astype(np.float32)
        shifted_tone = apply_voice_style(tone, "high", sample_rate)
        frequencies = np.fft.rfftfreq(tone.size, d=1 / sample_rate)
        dominant_frequency = frequencies[
            np.argmax(np.abs(np.fft.rfft(shifted_tone)))
        ]
        self.assertAlmostEqual(dominant_frequency, 209.0, delta=2.0)

    def test_native_mode_fallback_parity(self):
        text = "อ๊าาาาาาา"
        python_result = normalize(text)
        old = os.environ.get("PYTHAITTS_NATIVE")
        os.environ["PYTHAITTS_NATIVE"] = "0"
        try:
            python_only = normalize(text)
        finally:
            if old is None:
                os.environ.pop("PYTHAITTS_NATIVE", None)
            else:
                os.environ["PYTHAITTS_NATIVE"] = old
        self.assertEqual(python_only, python_result)

    def test_native_mode_kokoro_parity(self):
        ipa = "/sa˨˩.wat̚˨˩.diː˧/"
        from pythaitts.pretrained.fastthaig2p.kokoro import ipa_to_kokoro
        old = os.environ.get("PYTHAITTS_NATIVE")
        os.environ["PYTHAITTS_NATIVE"] = "0"
        try:
            python_result = ipa_to_kokoro(ipa)
        finally:
            if old is None:
                os.environ.pop("PYTHAITTS_NATIVE", None)
            else:
                os.environ["PYTHAITTS_NATIVE"] = old
        self.assertEqual(python_result, "sa↓.wat↓.diː→")

    def test_normalizer_abbreviation(self):
        self.assertIn("มกราคม", normalize("ม.ค."))
        self.assertIn("ด็อกเตอร์", normalize("ดร."))

    def test_normalizer_english_acronyms_vs_words(self):
        # Single letters and initialisms should be spelled out in Thai
        self.assertEqual(normalize("แผน A"), "แผน เอ")
        self.assertEqual(normalize("ส่ง SMS"), "ส่ง เอสเอ็มเอส")
        self.assertEqual(normalize("เปิด URL"), "เปิด ยูอาร์แอล")
        # Pronounceable English words should be kept for English G2P
        self.assertIn("Hello", normalize("สวัสดี Hello"))
        self.assertIn("meeting", normalize("มี meeting วันนี้"))
        # Contractions should expand
        self.assertIn("do not", normalize("I don't know"))

    def test_kokoro_ipa_mapping(self):
        result = ipa_to_kokoro("/sa˨˩.wat̚˨˩.diː˧/ /kʰrap̚˦˥/")
        self.assertEqual(result, "sa↓.wat↓.diː→ kʰrap↑")

    def test_kokoro_distinct_tones(self):
        tones = {
            "˧": "→",    # mid
            "˨˩": "↓",   # low
            "˥˩": "↘",   # falling
            "˦˥": "↑",   # high
            "˩˩˦": "↗",  # rising
        }
        for chao, arrow in tones.items():
            self.assertEqual(ipa_to_kokoro(f"/maː{chao}/"), f"maː{arrow}")

    def test_tokenizer_and_g2p(self):
        g2p = G2P()
        result = g2p.convert("กินข้าว")
        self.assertIn("kin˧", result)
        self.assertIn("kʰaːw˥˩", result)

    def test_en_to_ipa_and_en_ipa_to_thai_ipa(self):
        # Dictionary word -> English IPA -> Thai IPA
        self.assertEqual(en_to_ipa("computer"), "/kəmˈpjuː.tɚ/")
        self.assertEqual(en_ipa_to_thai_ipa("/kəmˈpjuː.tɚ/"), "/kʰɔm˧.pʰiw˧.tɤː˥˩/")
        self.assertEqual(en_g2p("computer"), "/kʰɔm˧.pʰiw˧.tɤː˥˩/")

        # S-cluster epenthesis (stream -> sa˨˩.triːm...)
        self.assertTrue(en_g2p("streaming").startswith("/sa˨˩.triː"))

        # EnglishG2P class interface
        eng = EnglishG2P()
        self.assertEqual(eng("project"), "/proː˧.t͡ɕek̚˨˩/")
        self.assertEqual(eng.to_thai_ipa("/həˈloʊ/"), "/heː˧.loː˧/")

        # OOV rule-based fallback
        oov_ipa = en_g2p("customizable")
        self.assertTrue(oov_ipa.startswith("/") and oov_ipa.endswith("/"))

    def test_g2p_thai_english_code_switching(self):
        g2p = G2P()
        result = g2p.convert("วันนี้เรามี meeting เรื่อง project ใหม่")
        self.assertIn("/miː˧.tiŋ˥˩/", result)
        self.assertIn("/proː˧.t͡ɕek̚˨˩/", result)
        kokoro_str = ipa_to_kokoro(result)
        self.assertIn("miː→.tiŋ↘", kokoro_str)
        self.assertIn("proː→.ʨek↓", kokoro_str)


class TestFastThaiG2PIntegration(unittest.TestCase):
    """Test FastThaiG2P integration via pythaitts.TTS"""

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_initialization(self, mock_fastthaig2p_cls):
        mock_instance = Mock()
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS(pretrained="fastthaig2p")
        self.assertIsNotNone(tts.model)
        self.assertEqual(tts.pretrained, "fastthaig2p")
        mock_fastthaig2p_cls.assert_called_once_with(device="cpu")

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_default_initialization(self, mock_fastthaig2p_cls):
        """Test that FastThaiG2P is initialized by default when no pretrained is specified"""
        mock_instance = Mock()
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS()
        self.assertIsNotNone(tts.model)
        self.assertEqual(tts.pretrained, "fastthaig2p")
        mock_fastthaig2p_cls.assert_called_once_with(device="cpu")

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_case_insensitive_name(self, mock_fastthaig2p_cls):
        mock_instance = Mock()
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS(pretrained="FastThaiG2P")
        self.assertIsNotNone(tts.model)
        self.assertEqual(tts.pretrained, "FastThaiG2P")

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_tts_file_call(self, mock_fastthaig2p_cls):
        mock_instance = Mock()
        mock_instance.return_value = "/tmp/output.wav"
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS(pretrained="fastthaig2p")
        result = tts.tts("สวัสดีครับ", filename="/tmp/test.wav")

        mock_instance.assert_called_once()
        call_args = mock_instance.call_args
        self.assertEqual(call_args.kwargs['text'], "สวัสดีครับ")
        self.assertEqual(call_args.kwargs['speaker_idx'], "thai_som")
        self.assertEqual(call_args.kwargs['filename'], "/tmp/test.wav")
        self.assertEqual(call_args.kwargs['return_type'], "file")
        self.assertEqual(result, "/tmp/output.wav")

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_tts_waveform_call(self, mock_fastthaig2p_cls):
        mock_instance = Mock()
        dummy_audio = np.zeros(24000, dtype=np.float32)
        mock_instance.return_value = dummy_audio
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS(pretrained="fastthaig2p")
        result = tts.tts("สวัสดีครับ", return_type="waveform")

        call_args = mock_instance.call_args
        self.assertEqual(call_args.kwargs['return_type'], "waveform")
        self.assertEqual(result.shape, (24000,))

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_speaker_default_mapping(self, mock_fastthaig2p_cls):
        mock_instance = Mock()
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS(pretrained="fastthaig2p")
        # Default speaker_idx in tts() is Linda, should map to thai_som
        tts.tts("สวัสดีครับ")
        call_args = mock_instance.call_args
        self.assertEqual(call_args.kwargs['speaker_idx'], "thai_som")

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_voice_style_forwarded(self, mock_fastthaig2p_cls):
        mock_instance = Mock()
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS(pretrained="fastthaig2p")
        tts.tts("สวัสดี", voice_style="warm")

        self.assertEqual(mock_instance.call_args.kwargs["voice_style"], "warm")

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_stream_voice_style_forwarded(self, mock_fastthaig2p_cls):
        mock_instance = Mock()
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS(pretrained="fastthaig2p")
        tts.stream("สวัสดี", voice_style="soft")

        self.assertEqual(mock_instance.stream.call_args.kwargs["voice_style"], "soft")

    def test_voice_style_is_restricted_to_fastthaig2p(self):
        tts = object.__new__(TTS)
        tts.pretrained = "vachana"
        tts.model = Mock()

        with self.assertRaisesRegex(ValueError, "only by FastThaiG2P"):
            tts.tts("สวัสดี", voice_style="high")

    @patch('pythaitts.pretrained.fastthaig2p.FastThaiG2P')
    def test_fastthaig2p_with_preprocessing(self, mock_fastthaig2p_cls):
        mock_instance = Mock()
        mock_instance.return_value = "/tmp/output.wav"
        mock_fastthaig2p_cls.return_value = mock_instance

        tts = TTS(pretrained="fastthaig2p")
        tts.tts("มี 5 คนๆ", preprocess=True)

        call_args = mock_instance.call_args
        processed_text = call_args.kwargs['text']
        self.assertNotIn("5", processed_text)
        self.assertNotIn("ๆ", processed_text)
        self.assertIn("ห้า", processed_text)
        self.assertIn("คนคน", processed_text)


class TestFastThaiG2PDirect(unittest.TestCase):
    """Direct unit tests for FastThaiG2P class in fastthaig2p/tts.py"""

    def test_generate_converts_text_once(self):
        model = object.__new__(FastThaiG2P)
        model._onnx = True
        model.sample_rate = 24000
        model._voice = [np.zeros((1, 256), dtype=np.float32)]
        model._vocab = {"a": 1}
        model.speed = 1.0
        model.MAX_PHONEMES = 510
        model._phoneme_cache = {}
        model._phoneme_cache_limit = 512
        model._phoneme_cache_lock = __import__("threading").Lock()
        model._session = Mock()
        model._session.run.return_value = (
            np.zeros(240, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
        )
        model._text_to_phonemes = Mock(return_value="a")

        model.generate("สวัสดี")

        model._text_to_phonemes.assert_called_once_with(
            "สวัสดี",
            custom_dict=None,
        )

    @patch('onnxruntime.InferenceSession')
    @patch('pythaitts.pretrained.fastthaig2p.tts._default_asset')
    def test_direct_tts_call_waveform(self, mock_default_asset, mock_session_cls):
        import tempfile, json
        # Create a dummy config file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fp:
            json.dump({"vocab": {"a": 1, "b": 2}}, fp)
            dummy_config = fp.name
        # Create dummy voicepack
        with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as fp:
            np.save(fp.name, np.zeros((510, 1, 256), dtype=np.float32))
            dummy_voicepack = fp.name
        # Create dummy onnx
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as fp:
            dummy_onnx = fp.name

        try:
            model = FastThaiG2P(
                model_path=dummy_onnx,
                voicepack_path=dummy_voicepack,
                config_path=dummy_config,
            )

            # Mock generate
            dummy_audio = np.array([0.1, -0.2, 0.3], dtype=np.float32)
            model.generate = Mock(return_value=dummy_audio)

            # Test waveform return
            out = model("สวัสดี", return_type="waveform")
            self.assertTrue(np.array_equal(out, dummy_audio))

            # Test invalid speaker
            with self.assertRaises(ValueError):
                model("สวัสดี", speaker_idx="unsupported_voice")

            # Test Linda maps to thai_som
            model.synthesize = Mock(return_value="test.wav")
            model("สวัสดี", speaker_idx="Linda", filename="test.wav")
            model.synthesize.assert_called_once_with("สวัสดี", "test.wav")

        finally:
            for p in (dummy_config, dummy_voicepack, dummy_onnx):
                if os.path.exists(p):
                    os.unlink(p)


if __name__ == '__main__':
    unittest.main()
