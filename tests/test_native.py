# -*- coding: utf-8 -*-
"""Parity checks for the optional C++ audio helpers.

The extension only accelerates code with an exact Python equivalent. These
tests keep it that way: same PCM bytes, same fade curve.
"""
import os
import unittest

import numpy as np

from pythaitts import _native


def _without_native():
    os.environ["PYTHAITTS_NATIVE"] = "0"


@unittest.skipIf(not _native.available(), "native extension not built")
class TestNativeAudio(unittest.TestCase):
    def setUp(self):
        self._previous = os.environ.get("PYTHAITTS_NATIVE")

    def tearDown(self):
        if self._previous is None:
            os.environ.pop("PYTHAITTS_NATIVE", None)
        else:
            os.environ["PYTHAITTS_NATIVE"] = self._previous

    def test_pcm16_matches_python(self):
        from pythaitts.pretrained.fastthaig2p.tts import _float32_to_pcm16

        audio = np.random.default_rng(0).uniform(-1.5, 1.5, 1000).astype(np.float32)
        audio = np.concatenate([audio, np.array([-1.0, 0.0, 1.0], dtype=np.float32)])

        native = _float32_to_pcm16(audio)
        _without_native()
        python = _float32_to_pcm16(audio)

        np.testing.assert_array_equal(native, python)

    def test_crossfade_matches_python(self):
        from pythaitts.realtime import crossfade_audio

        left = np.linspace(-0.5, 0.5, 480, dtype=np.float32)
        right = np.linspace(0.5, -0.5, 480, dtype=np.float32)

        native = crossfade_audio(left, right, 10.0, 24000)
        _without_native()
        python = crossfade_audio(left, right, 10.0, 24000)

        np.testing.assert_allclose(native, python, atol=1e-6)

    def test_environment_flag_disables_native(self):
        _without_native()
        self.assertFalse(_native.available())
        self.assertIsNone(_native.float32_to_pcm16([0.5]))
        self.assertIsNone(_native.crossfade([0.1, 0.2], [0.2, 0.1], 1))


if __name__ == "__main__":
    unittest.main()
