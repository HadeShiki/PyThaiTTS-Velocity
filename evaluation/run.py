import argparse
import csv
import time
import wave
from pathlib import Path

from evaluation.common import CASES_PATH, load_cases, write_ratings_template


def synthesize(
    model_name,
    system,
    output_dir,
    cases_path=CASES_PATH,
    model_kwargs=None,
):
    from pythaitts import TTS

    cases = load_cases(cases_path)
    output_dir = Path(output_dir)
    system_dir = output_dir / system
    system_dir.mkdir(parents=True, exist_ok=True)
    tts = TTS(pretrained=model_name, **(model_kwargs or {}))
    manifest_path = system_dir / "manifest.csv"

    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as manifest_file:
        fields = ("case_id", "category", "text", "audio_path", "generation_seconds", "audio_seconds", "rtf")
        writer = csv.DictWriter(manifest_file, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            audio_path = system_dir / f"{case['id']}.wav"
            started = time.perf_counter()
            tts.tts(case["text"], filename=str(audio_path))
            generation_seconds = time.perf_counter() - started
            with wave.open(str(audio_path), "rb") as audio_file:
                audio_seconds = audio_file.getnframes() / audio_file.getframerate()
            writer.writerow(
                {
                    "case_id": case["id"],
                    "category": case["category"],
                    "text": case["text"],
                    "audio_path": audio_path.name,
                    "generation_seconds": f"{generation_seconds:.6f}",
                    "audio_seconds": f"{audio_seconds:.6f}",
                    "rtf": f"{generation_seconds / audio_seconds:.6f}" if audio_seconds > 0 else "",
                }
            )

    ratings_path = system_dir / "ratings_template.csv"
    write_ratings_template(ratings_path, cases, system)
    return manifest_path, ratings_path


def main():
    parser = argparse.ArgumentParser(description="Generate audio for Thai TTS quality evaluation.")
    parser.add_argument("--model", default="fastthaig2p")
    parser.add_argument("--system", required=True, help="Anonymous system label, such as A or B.")
    parser.add_argument("--output-dir", default="evaluation_runs")
    parser.add_argument("--cases", default=str(CASES_PATH))
    parser.add_argument("--model-path")
    parser.add_argument("--voicepack-path")
    parser.add_argument("--config-path")
    args = parser.parse_args()

    model_kwargs = {
        key: value
        for key, value in (
            ("model_path", args.model_path),
            ("voicepack_path", args.voicepack_path),
            ("config_path", args.config_path),
        )
        if value is not None
    }
    manifest, ratings = synthesize(
        args.model,
        args.system,
        args.output_dir,
        args.cases,
        model_kwargs=model_kwargs,
    )
    print(f"Audio manifest: {manifest}")
    print(f"Ratings template: {ratings}")
    print("Rate each item from 1 (poor) to 5 (excellent).")


if __name__ == "__main__":
    main()
