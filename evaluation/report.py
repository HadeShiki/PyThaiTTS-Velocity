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
    with open(output_path, "w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Summarize Thai TTS listener ratings.")
    parser.add_argument("ratings_csv")
    parser.add_argument("--output", default="evaluation_summary.csv")
    args = parser.parse_args()
    rows = summarize(args.ratings_csv)
    write_report(rows, Path(args.output))
    print(f"Summary: {args.output}")
    for row in rows:
        print(
            row["system"],
            row["category"],
            "naturalness=" + str(row["naturalness_mean"]),
            "pronunciation=" + str(row["pronunciation_mean"]),
            "prosody=" + str(row["prosody_mean"]),
        )


if __name__ == "__main__":
    main()
