#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Simple demo script for PyThaiTTS
This script demonstrates Thai text-to-speech synthesis using PyThaiTTS.
"""

import asyncio
import tempfile
from pathlib import Path

from pythaitts import TTS, TTSConfig
from pythaitts.audio import measure_audio, normalize_loudness, write_wav

def main():
    print("=" * 60)
    print("PyThaiTTS Demo - Thai Text-to-Speech")
    print("=" * 60)
    print()
    
    # Initialize TTS with default model (fastthaig2p) via TTSConfig
    print("Initializing TTS model (fastthaig2p)...")
    try:
        tts = TTS(config=TTSConfig(pretrained="fastthaig2p"))
        print("✓ TTS model loaded successfully!")
        print(f"Sample rate: {tts.sample_rate} Hz, voices: {tts.voices()}")
        print()
        
        # Sample Thai text
        text = "สวัสดีครับ ยินดีต้อนรับสู่ พายไทยทีทีเอส"
        print(f"Input text: {text}")
        print()
        
        # Generate speech and save to file
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"output_{timestamp}.wav"
        print(f"Generating speech and saving to {output_file}...")
        result = tts.tts(text, filename=output_file)
        print(f"✓ Speech generated successfully!")
        print(f"Output saved to: {result}")
        print()
        
        # Also demonstrate getting waveform (float32 mono, [-1, 1])
        print("Generating waveform...")
        waveform = tts.tts(text, return_type="waveform")
        print(f"✓ Waveform generated successfully!")
        print(f"Waveform dtype/shape: {waveform.dtype} {waveform.shape}")
        print()

        # Demonstrate custom word pronunciation dictionary
        print("Demonstrating custom word pronunciation dictionary...")
        custom_dict = {"พายไทยทีทีเอส": "พาย-ไทย-ที-ที-เอส"}
        waveform_custom = tts.tts(text, custom_dict=custom_dict, return_type="waveform")
        print(f"✓ Custom pronunciation waveform generated! Shape: {waveform_custom.shape}")
        print()

        # Persist a user lexicon so pronunciations survive restarts
        print("Demonstrating persistent user lexicon...")
        lexicon_path = Path(tempfile.gettempdir()) / "pythaitts_demo_lexicon.json"
        tts.add_custom_word("เพชรบุรี", "เพ็ดชะบุรี", lexicon_path=lexicon_path)
        print(f"✓ Lexicon saved to: {lexicon_path}")
        print()

        # SSML-lite: real silence break + faster/louder prosody segment
        print("Demonstrating SSML-lite (break / prosody)...")
        ssml = (
            '<speak>สวัสดีครับ<break time="600ms"/>'
            '<prosody rate="1.4" volume="+3dB">ช่วงนี้พูดเร็วขึ้น</prosody>'
            " จบครับ</speak>"
        )
        waveform_ssml = tts.tts(ssml, return_type="waveform")
        print(f"✓ SSML waveform generated! Shape: {waveform_ssml.shape}")
        print()

        # Loudness normalization + delivery-rate conversion (24 kHz -> 16 kHz)
        print("Demonstrating loudness normalization and resampling...")
        before = measure_audio(waveform)
        normalized = normalize_loudness(waveform, target_rms_dbfs=-16.0)
        after = measure_audio(normalized)
        tel_path = Path(tempfile.gettempdir()) / "pythaitts_demo_16k.wav"
        write_wav(tel_path, normalized, tts.sample_rate, target_sample_rate=16000)
        print(f"✓ RMS {before['rms_dbfs']:.1f} dBFS -> {after['rms_dbfs']:.1f} dBFS; saved {tel_path}")
        print()

        # Async API
        print("Demonstrating async synthesis (atts)...")
        waveform_async = asyncio.run(tts.atts(text, return_type="waveform"))
        print(f"✓ Async waveform generated! Shape: {waveform_async.shape}")
        print()
        
        print("=" * 60)
        print("Demo completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"✗ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
