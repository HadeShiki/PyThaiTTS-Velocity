# -*- coding: utf-8 -*-
"""Phase 2-4 tests: G2P/engine caches, native-buffer PCM, prefetch,
async API, ONNX options, SSML-lite, LLM-text cleanup, extended number
formats, persistent lexicon, loudness/resample, and evaluation RTF.
"""
import asyncio
import csv
import json
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pythaitts import TTS
from pythaitts._onnx import build_session_options, resolve_providers
from pythaitts.audio import (
    float32_to_pcm16_array,
    measure_audio,
    normalize_loudness,
    resample,
    soft_limit,
    to_waveform,
    write_wav,
)
from pythaitts.pretrained.fastthaig2p import G2P, Tokenizer, get_shared_g2p
from pythaitts.pretrained.fastthaig2p.normalizer import normalize as g2p_normalize
from pythaitts.preprocess import (
    clean_llm_text,
    load_custom_dict,
    preprocess_text,
    save_custom_dict,
    update_lexicon,
)
from pythaitts.realtime import aiter_sync, prefetch_ordered
from pythaitts.ssml import is_ssml, parse_ssml, strip_ssml


class TestNativeBufferPCM(unittest.TestCase):
    def test_pcm16_array_values(self):
        out = float32_to_pcm16_array(np.array([0.0, 0.5, -1.0, 2.0], dtype=np.float32))
        self.assertEqual(out.dtype, np.int16)
        np.testing.assert_array_equal(out, [0, 16383, -32767, 32767])


class TestG2PCaches(unittest.TestCase):
    def test_shared_g2p_singleton(self):
        self.assertIs(get_shared_g2p(), get_shared_g2p())

    def test_convert_cache_and_custom_version(self):
        g2p = G2P()
        first = g2p.convert("สวัสดี")
        size_after_first = len(g2p._convert_cache)
        second = g2p.convert("สวัสดี")
        self.assertEqual(first, second)
        self.assertEqual(len(g2p._convert_cache), size_after_first)

        g2p.add_custom_dict({"สวัสดี": "สวัสดีครับ"})
        third = g2p.convert("สวัสดี")
        self.assertNotEqual(third, first)
        self.assertIn("kʰrap̚", third)

    def test_tokenizer_engine_reused_after_word_toggle(self):
        tokenizer = Tokenizer()
        tokenizer.tokenize("สวัสดีครับ")
        base_engine = tokenizer._engine
        tokenizer.add_words(["คำพิเศษทดสอบ"])
        tokenizer.tokenize("คำพิเศษทดสอบ")
        tokenizer.remove_words(["คำพิเศษทดสอบ"])
        tokenizer.tokenize("สวัสดีครับ")
        self.assertIs(tokenizer._engine, base_engine)


class TestPrefetchAndAsync(unittest.TestCase):
    def test_prefetch_order_and_lookahead(self):
        started = []
        lock = threading.Lock()

        def generate(chunk):
            with lock:
                started.append(chunk)
            time.sleep(0.05)
            return chunk

        results = prefetch_ordered(["a", "b", "c"], generate)
        self.assertEqual(next(results), "a")
        time.sleep(0.02)
        # With lookahead, "b" was submitted before "a" was yielded, so the
        # single worker has already started it while we hold "a".
        self.assertIn("b", started)
        self.assertEqual(list(results), ["b", "c"])

    def test_aiter_sync(self):
        async def collect():
            return [x async for x in aiter_sync(iter([1, 2, 3]))]

        self.assertEqual(asyncio.run(collect()), [1, 2, 3])


class _StubModel:
    sample_rate = 24000
    SUPPORTED_VOICES = ["thai_som"]

    def __init__(self):
        self.calls = []

    def __call__(self, text, speaker_idx=None, return_type="waveform", filename=None, **kw):
        self.calls.append((text, dict(kw)))
        return np.full(2400, 0.1, dtype=np.float32)

    def add_custom_dict(self, custom):
        self.calls.append(("add_custom_dict", custom))

    def stream(self, **kwargs):
        yield np.full(100, 0.2, dtype=np.float32)
        yield np.full(100, 0.3, dtype=np.float32)


def _wrapper(model, pretrained="fastthaig2p"):
    tts = object.__new__(TTS)
    tts.pretrained = pretrained
    tts.model = model
    tts.custom_dict = None
    return tts


class TestAsyncWrapper(unittest.TestCase):
    def test_atts(self):
        tts = _wrapper(_StubModel())
        out = asyncio.run(tts.atts("สวัสดี", return_type="waveform", preprocess=False))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(len(out), 2400)

    def test_astream(self):
        tts = _wrapper(_StubModel())

        async def collect():
            return [chunk async for chunk in tts.astream("สวัสดี")]

        chunks = asyncio.run(collect())
        self.assertEqual(len(chunks), 2)


class TestOnnxHelpers(unittest.TestCase):
    def test_resolve_providers(self):
        self.assertEqual(resolve_providers(None), ["CPUExecutionProvider"])
        self.assertEqual(resolve_providers(["CUDAExecutionProvider"]), ["CUDAExecutionProvider"])

    def test_build_session_options(self):
        class FakeOptions:
            pass

        class FakeGraphOpt:
            ORT_ENABLE_EXTENDED = 2

        class FakeOrt:
            GraphOptimizationLevel = FakeGraphOpt

            @staticmethod
            def SessionOptions():
                return FakeOptions()

        opts = build_session_options(
            FakeOrt,
            intra_op_threads=4,
            inter_op_threads=2,
            graph_optimization_level="extended",
        )
        self.assertEqual(opts.intra_op_num_threads, 4)
        self.assertEqual(opts.inter_op_num_threads, 2)
        self.assertEqual(opts.graph_optimization_level, 2)


class TestSSML(unittest.TestCase):
    def test_parse_break_and_prosody(self):
        text = (
            '<speak>สวัสดี<break time="500ms"/>หยุด '
            '<prosody rate="1.5" volume="+3dB">เร็ว</prosody> จบ</speak>'
        )
        segments = parse_ssml(text)
        self.assertEqual([s.text for s in segments], ["สวัสดี", "หยุด", "เร็ว", "จบ"])
        self.assertEqual(segments[1].pause_before_ms, 500.0)
        self.assertEqual(segments[2].speed, 1.5)
        self.assertEqual(segments[2].gain_db, 3.0)

    def test_parse_fragment_and_percent(self):
        segments = parse_ssml('ก<break strength="strong"/>ข')
        self.assertEqual(segments[1].pause_before_ms, 1000.0)
        pct = parse_ssml('<prosody rate="150%" volume="50%">x</prosody>')
        self.assertEqual(pct[0].speed, 1.5)
        self.assertAlmostEqual(pct[0].gain_db, -6.02, places=2)

    def test_strip_ssml_becomes_comma_pause(self):
        flat = strip_ssml('<speak>สวัสดี<break time="500ms"/>ครับ</speak>')
        self.assertEqual(flat, "สวัสดี, ครับ")
        self.assertTrue(is_ssml("<speak>x</speak>"))
        self.assertFalse(is_ssml("สวัสดีธรรมดา"))

    def test_ssml_through_wrapper(self):
        model = _StubModel()
        tts = _wrapper(model)
        ssml = (
            '<speak>สวัสดี<break time="500ms"/>'
            '<prosody rate="1.5" volume="+6dB">เร็ว</prosody></speak>'
        )
        out = tts.tts(ssml, return_type="waveform")
        speeds = [kw.get("speed") for _, kw in model.calls]
        self.assertIn(1.5, speeds)
        # 500ms of silence at 24kHz sits between the two 2400-sample segments.
        silence = out[2400:2400 + 12000]
        self.assertEqual(len(silence), 12000)
        self.assertTrue(np.all(silence == 0))
        # +6dB roughly doubles the 0.1 amplitude of the second segment.
        self.assertGreater(float(np.max(out[-2400:])), 0.19)


class TestCleanLLMAndNumbers(unittest.TestCase):
    def test_clean_llm_text(self):
        raw = "# หัวข้อ\n\n**สวัสดี** [ลิงก์](https://example.com) ดู https://x.com 🎉\n```python\nprint(1)\n```"
        cleaned = clean_llm_text(raw)
        self.assertIn("หัวข้อ", cleaned)
        self.assertIn("สวัสดี", cleaned)
        self.assertIn("ลิงก์", cleaned)
        self.assertIn("print(1)", cleaned)
        self.assertNotIn("https", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("🎉", cleaned)

    def test_preprocess_extended_formats(self):
        out = preprocess_text(
            "IP 192.168.1.1 ช่วง 1-5 วันที่ 3/2/2567 ลด 50% ราคา ฿100 โทร 081-234-5678"
        )
        self.assertIn("หนึ่งเก้าสอง จุด หนึ่งหกแปด จุด หนึ่ง จุด หนึ่ง", out)
        self.assertIn("หนึ่ง ถึง ห้า", out)
        self.assertIn("สาม กุมภาพันธ์ สองพันห้าร้อยหกสิบเจ็ด", out)
        self.assertIn("ห้าสิบ เปอร์เซ็นต์", out)
        self.assertIn("หนึ่งร้อย บาท", out)
        # Phone numbers keep the grouped digit reading (range must not eat them).
        self.assertIn("ศูนย์ แปด หนึ่ง", out)

    def test_g2p_normalizer_extended_formats(self):
        out = g2p_normalize("IP 10.0.0.1")
        self.assertIn("หนึ่งศูนย์ จุด ศูนย์ จุด ศูนย์ จุด หนึ่ง", out)
        dated = g2p_normalize("วันที่ 1/1/2567")
        self.assertIn("มกราคม", dated)


class TestLexiconPersistence(unittest.TestCase):
    def test_save_update_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "lex.json"
            save_custom_dict({"เพชรบุรี": "เพ็ดชะบุรี"}, path)
            updated = update_lexicon(path, "กทม", "กรุงเทพมหานคร")
            self.assertEqual(updated["กทม"], "กรุงเทพมหานคร")
            self.assertEqual(load_custom_dict(path)["เพชรบุรี"], "เพ็ดชะบุรี")

    def test_wrapper_add_custom_word_merges_file(self):
        model = _StubModel()
        tts = _wrapper(model)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lex.json"
            save_custom_dict({"เดิม": "เดิิม"}, path)
            tts.add_custom_word("ใหม่", "ไหม", lexicon_path=path)
            loaded = load_custom_dict(path)
            self.assertEqual(loaded["เดิม"], "เดิิม")
            self.assertEqual(loaded["ใหม่"], "ไหม")
            self.assertEqual(tts.custom_dict["ใหม่"], "ไหม")


class TestLoudnessAndResample(unittest.TestCase):
    def test_soft_limit(self):
        out = soft_limit(np.array([2.0, -2.0, 0.5, 0.99], dtype=np.float32), ceiling=0.99)
        self.assertTrue(np.all(np.abs(out) <= 1.0))
        self.assertAlmostEqual(float(out[2]), 0.5, places=6)
        self.assertAlmostEqual(float(out[3]), 0.99, places=6)
        self.assertGreater(float(out[0]), 0.99)

    def test_to_waveform_soft_limiter(self):
        hard = to_waveform(np.array([2.0, -2.0], dtype=np.float32))
        soft = to_waveform(np.array([2.0, -2.0], dtype=np.float32), limiter="soft")
        np.testing.assert_array_equal(hard, [1.0, -1.0])
        self.assertTrue(np.all(np.abs(soft) <= 1.0))
        self.assertTrue(np.all(soft != 0))

    def test_measure_and_normalize(self):
        stats = measure_audio(np.full(1000, 0.5, dtype=np.float32))
        self.assertAlmostEqual(stats["peak"], 0.5)
        self.assertAlmostEqual(stats["rms_dbfs"], 20 * np.log10(0.5), places=4)

        quiet = np.full(24000, 0.01, dtype=np.float32)
        normed = normalize_loudness(quiet, target_rms_dbfs=-16.0)
        self.assertAlmostEqual(measure_audio(normed)["rms_dbfs"], -16.0, places=3)
        silence = normalize_loudness(np.zeros(100, dtype=np.float32))
        self.assertTrue(np.all(silence == 0))

    def test_resample_and_write_target_rate(self):
        self.assertEqual(len(resample(np.zeros(24000, dtype=np.float32), 24000, 16000)), 16000)
        self.assertEqual(len(resample(np.zeros(100, dtype=np.float32), 24000, 24000)), 100)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_wav(
                Path(tmp) / "o.wav",
                np.zeros(2400, dtype=np.float32),
                24000,
                target_sample_rate=16000,
            )
            with wave.open(str(path), "rb") as wf:
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnframes(), 1600)


class TestEvaluationRTF(unittest.TestCase):
    def test_manifest_has_rtf_and_report_aggregates(self):
        cases = [{"id": "case_01", "category": "tones", "text": "ปา"}]

        class FakeTTS:
            def __init__(self, pretrained):
                self.pretrained = pretrained

            def tts(self, text, filename):
                with wave.open(filename, "wb") as f:
                    f.setnchannels(1)
                    f.setsampwidth(2)
                    f.setframerate(24000)
                    f.writeframes(b"\x00\x00" * 24000)
                return filename

        from evaluation.report import summarize_rtf
        from evaluation.run import synthesize

        with tempfile.TemporaryDirectory() as directory:
            cases_path = Path(directory) / "cases.jsonl"
            cases_path.write_text(
                "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases),
                encoding="utf-8",
            )
            with patch("pythaitts.TTS", FakeTTS):
                manifest, _ = synthesize(
                    "fastthaig2p", "A", directory, cases_path=cases_path
                )
            with open(manifest, encoding="utf-8-sig", newline="") as source:
                row = next(csv.DictReader(source))
            self.assertIn("rtf", row)
            self.assertGreater(float(row["rtf"]), 0.0)

            rtf_rows = summarize_rtf([manifest])
            self.assertEqual(rtf_rows[0]["system"], "A")
            self.assertEqual(rtf_rows[0]["rtf_cases"], 1)
            self.assertAlmostEqual(
                float(rtf_rows[0]["rtf_total"]), float(row["rtf"]), places=3
            )


if __name__ == "__main__":
    unittest.main()
