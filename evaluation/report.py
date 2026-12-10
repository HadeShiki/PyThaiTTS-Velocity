import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from evaluation.common import SCORE_FIELDS, load_cases


def summarize(ratings_path, cases_path=None):
    cases = load_cases(cases_path) if cases_path else load_cases()
    categories = {case["id"]: case["category"] for case in cases}
    scores = defaultdict(lambda: defaultdict(list))

    with open(ratings_path, encoding="utf-8-sig", newline="") as source:
        for row_number, row in enumerate(csv.DictReader(source), start=2):
            case_id = row.get("case_id", "").strip()
            system = row.get("system", "").strip()
            if case_id not in categories:
                raise ValueError(f"Unknown case_id on row {row_number}: {case_id}")
            if not system:
                raise ValueError(f"Missing system label on row {row_number}.")
            for field in SCORE_FIELDS:
                value = row.get(field, "").strip()
                if not value:
                    continue
                score = int(value)
                if score < 1 or score > 5:
                    raise ValueError(f"{field} must be between 1 and 5 on row {row_number}.")
                scores[(system, categories[case_id])][field].append(score)

    rows = []
    for (system, category), measures in sorted(scores.items()):
        row = {"system": system, "category": category}
        for field in SCORE_FIELDS:
            values = measures[field]
            row[f"{field}_n"] = len(values)
            row[f"{field}_mean"] = f"{statistics.mean(values):.2f}" if values else ""
        rows.append(row)
    return rows


def write_report(rows, output_path):
    fields = ("system", "category") + tuple(
        name
        for field in SCORE_FIELDS
        for name in (f"{field}_n", f"{field}_mean")
    )
    if any("rtf_total" in row for row in rows):
        fields += ("rtf_cases", "rtf_total", "rtf_median")
    with open(output_path, "w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize_rtf(manifest_paths):
    """Aggregate real-time factors from synthesis manifests.

    The system label is the manifest's parent directory name (the
    ``evaluation_runs/<system>/manifest.csv`` layout), falling back to the
    file stem for flat layouts. RTF is reported both as
    total-generation/total-audio and as the median per-case ratio.
    """
    per_system = defaultdict(lambda: {"gen": [], "audio": [], "rtf": []})
    for manifest_path in manifest_paths:
        path = Path(manifest_path)
        system = path.parent.name if path.name == "manifest.csv" else path.stem
        with open(path, encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                try:
                    generation = float(row.get("generation_seconds") or "")
                    audio = float(row.get("audio_seconds") or "")
                except (TypeError, ValueError):
                    continue
                if generation < 0 or audio <= 0:
                    continue
                bucket = per_system[system]
                bucket["gen"].append(generation)
                bucket["audio"].append(audio)
                bucket["rtf"].append(generation / audio)

    rows = []
    for system in sorted(per_system):
        bucket = per_system[system]
        total_gen = sum(bucket["gen"])
        total_audio = sum(bucket["audio"])
        rows.append(
            {
                "system": system,
                "category": "all",
                "rtf_cases": len(bucket["rtf"]),
                "rtf_total": f"{total_gen / total_audio:.4f}" if total_audio > 0 else "",
                "rtf_median": f"{statistics.median(bucket['rtf']):.4f}" if bucket["rtf"] else "",
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Summarize Thai TTS listener ratings.")
    parser.add_argument("ratings_csv")
    parser.add_argument("--output", default="evaluation_summary.csv")
    parser.add_argument(
        "--manifest",
        action="append",
        default=[],
        help="Synthesis manifest.csv (repeatable) to include RTF columns.",
    )
    args = parser.parse_args()
    rows = summarize(args.ratings_csv)
    if args.manifest:
        rtf_by_system = {row["system"]: row for row in summarize_rtf(args.manifest)}
        for row in rows:
            rtf_row = rtf_by_system.get(row["system"])
            if rtf_row:
                for key in ("rtf_cases", "rtf_total", "rtf_median"):
                    row[key] = rtf_row[key]
        # Systems present only in manifests still get an RTF-only row.
        known = {row["system"] for row in rows}
        for system, rtf_row in rtf_by_system.items():
            if system not in known:
                blank = {"system": system, "category": "all"}
                for field in SCORE_FIELDS:
                    blank[f"{field}_n"] = 0
                    blank[f"{field}_mean"] = ""
                blank.update(rtf_row)
                rows.append(blank)
    write_report(rows, Path(args.output))
    print(f"Summary: {args.output}")
    for row in rows:
        print(
            row["system"],
            row["category"],
            "naturalness=" + str(row.get("naturalness_mean", "")),
            "pronunciation=" + str(row.get("pronunciation_mean", "")),
            "prosody=" + str(row.get("prosody_mean", "")),
            "rtf=" + str(row.get("rtf_total", "")),
        )


if __name__ == "__main__":
    main()
