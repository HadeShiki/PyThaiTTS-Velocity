import argparse
import statistics
import time

import numpy as np
from pythaitts._native import available as native_available


def measure(func, repeats):
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = func()
        timings.append(time.perf_counter() - started)
    return timings, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="สวัสดีครับ ยินดีต้อนรับ")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--model", default="fastthaig2p")
    args = parser.parse_args()

    started = time.perf_counter()
    from pythaitts import TTS

    tts = TTS(pretrained=args.model)
    load_time = time.perf_counter() - started

    g2p_timings = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        tts.model._text_to_phonemes(args.text)
        g2p_timings.append(time.perf_counter() - started)

    timings, audio = measure(
        lambda: tts.tts(args.text, return_type="waveform"),
        args.repeats,
    )

    duration = len(audio) / tts.model.sample_rate
    median = statistics.median(timings)
    print(f"model_load_seconds={load_time:.4f}")
    print(f"native_cpp_enabled={native_available()}")
    print(f"g2p_median_seconds={statistics.median(g2p_timings):.6f}")
    print(f"cold_or_warm_median_seconds={median:.4f}")
    print(f"audio_seconds={duration:.4f}")
    print(f"real_time_factor={median / duration:.4f}")


if __name__ == "__main__":
    main()
