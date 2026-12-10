import csv
import json
from pathlib import Path


CASES_PATH = Path(__file__).with_name("quality_cases.jsonl")
RATING_FIELDS = (
    "listener_id",
    "case_id",
    "system",
    "naturalness",
    "pronunciation",
    "prosody",
    "notes",
)
SCORE_FIELDS = ("naturalness", "pronunciation", "prosody")


def load_cases(path=CASES_PATH):
    with open(path, encoding="utf-8") as source:
        cases = [json.loads(line) for line in source if line.strip()]
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation case IDs must be unique.")
    for case in cases:
        if not case.get("category") or not case.get("text"):
            raise ValueError("Each evaluation case needs a category and text.")
    return cases


def write_ratings_template(path, cases, system):
    with open(path, "w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=RATING_FIELDS)
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    "listener_id": "",
                    "case_id": case["id"],
                    "system": system,
                    "naturalness": "",
                    "pronunciation": "",
                    "prosody": "",
                    "notes": "",
                }
            )
