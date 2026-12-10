import csv
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from evaluation.common import load_cases, write_ratings_template
from evaluation.ab import prepare_study, summarize_responses
from evaluation.report import summarize, write_report
from evaluation.run import synthesize


class TestListeningEvaluation(unittest.TestCase):
    def test_quality_cases_have_unique_ids_and_required_fields(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 10)
        self.assertTrue(all(case["id"] and case["category"] and case["text"] for case in cases))
        vocabulary_cases = {
            case["id"]: case["text"]
            for case in cases
            if case["category"] == "vocabulary"
        }
        self.assertEqual(
            vocabulary_cases,
            {
                "vocabulary_01": "อยากได้คำอธิบายที่ชัดเจน",
                "vocabulary_02": "อินฟลูเอนเซอร์คนนี้คุยผ่านวิดีโอคอล",
                "vocabulary_03": "ยูทูบเบอร์คนนี้อธิบายได้เข้าใจง่าย",
            },
        )

    def test_ratings_template_and_category_summary(self):
        cases = [
            {"id": "question_01", "category": "questions", "text": "จริงหรือ"},
            {"id": "question_02", "category": "questions", "text": "ไปไหม"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            template = Path(directory) / "ratings.csv"
            write_ratings_template(template, cases, "A")
            with open(template, encoding="utf-8-sig", newline="") as source:
                ratings = list(csv.DictReader(source))
            ratings[0].update(
                listener_id="listener-1",
                naturalness="4",
                pronunciation="5",
                prosody="3",
            )
            ratings[1].update(
                listener_id="listener-2",
                naturalness="2",
                pronunciation="5",
                prosody="1",
            )
            with open(template, "w", encoding="utf-8-sig", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=ratings[0].keys())
                writer.writeheader()
                writer.writerows(ratings)

            rows = summarize(template, cases_path=self._write_cases(directory, cases))
            report_path = Path(directory) / "summary.csv"
            write_report(rows, report_path)
            self.assertTrue(report_path.exists())

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["category"], "questions")
        self.assertEqual(rows[0]["naturalness_mean"], "3.00")
        self.assertEqual(rows[0]["pronunciation_mean"], "5.00")
        self.assertEqual(rows[0]["prosody_mean"], "2.00")

    def test_summary_rejects_scores_outside_rating_scale(self):
        cases = [{"id": "case_01", "category": "tones", "text": "ปา"}]
        with tempfile.TemporaryDirectory() as directory:
            cases_path = self._write_cases(directory, cases)
            ratings_path = Path(directory) / "ratings.csv"
            with open(ratings_path, "w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(
                    destination,
                    fieldnames=(
                        "listener_id",
                        "case_id",
                        "system",
                        "naturalness",
                        "pronunciation",
                        "prosody",
                        "notes",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": "case_01",
                        "system": "A",
                        "naturalness": "6",
                    }
                )
            with self.assertRaises(ValueError):
                summarize(ratings_path, cases_path=cases_path)

    def test_synthesis_writes_manifest_and_rating_template(self):
        cases = [{"id": "case_01", "category": "tones", "text": "ปา"}]
        with tempfile.TemporaryDirectory() as directory:
            cases_path = self._write_cases(directory, cases)

            class FakeTTS:
                def __init__(self, pretrained):
                    self.pretrained = pretrained

                def tts(self, text, filename):
                    with wave.open(filename, "wb") as audio_file:
                        audio_file.setnchannels(1)
                        audio_file.setsampwidth(2)
                        audio_file.setframerate(24000)
                        audio_file.writeframes(b"\x00\x00" * 240)
                    return filename

            with patch("pythaitts.TTS", FakeTTS):
                manifest, ratings = synthesize(
                    "fastthaig2p",
                    "A",
                    directory,
                    cases_path=cases_path,
                )

            self.assertTrue(manifest.exists())
            self.assertTrue(ratings.exists())
            with open(manifest, encoding="utf-8-sig", newline="") as source:
                row = next(csv.DictReader(source))
            self.assertEqual(row["case_id"], "case_01")
            self.assertEqual(row["audio_seconds"], "0.010000")

    def test_blind_study_pairs_prompts_and_balances_clip_order(self):
        cases = [
            {"id": f"case_{index}", "category": "tones", "text": f"prompt {index}"}
            for index in range(4)
        ]
        with tempfile.TemporaryDirectory() as directory:
            manifest_a = self._write_manifest(directory, "A", cases)
            manifest_b = self._write_manifest(directory, "B", cases)
            html_path, answer_key_path = prepare_study(
                manifest_a,
                manifest_b,
                Path(directory) / "study",
                seed=23,
            )

            with open(answer_key_path, encoding="utf-8-sig", newline="") as source:
                answer_rows = list(csv.DictReader(source))
            html = html_path.read_text(encoding="utf-8")

            self.assertEqual(len(answer_rows), len(cases))
            self.assertEqual(
                sum(row["clip1_system"] == "A" for row in answer_rows),
                2,
            )
            self.assertNotIn("clip1_system", html)
            self.assertNotIn("clip2_system", html)
            for row in answer_rows:
                self.assertTrue(
                    (html_path.parent / "audio" / row["clip1_audio"]).exists()
                )
                self.assertTrue(
                    (html_path.parent / "audio" / row["clip2_audio"]).exists()
                )

    def test_ab_summary_ignores_missing_scores_and_counts_ties(self):
        with tempfile.TemporaryDirectory() as directory:
            answer_key = Path(directory) / "answer_key.csv"
            with open(answer_key, "w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(
                    destination,
                    fieldnames=(
                        "case_id",
                        "category",
                        "clip1_system",
                        "clip2_system",
                        "clip1_audio",
                        "clip2_audio",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": "case_01",
                        "category": "questions",
                        "clip1_system": "A",
                        "clip2_system": "B",
                    }
                )
                writer.writerow(
                    {
                        "case_id": "case_02",
                        "category": "questions",
                        "clip1_system": "B",
                        "clip2_system": "A",
                    }
                )

            responses = Path(directory) / "responses.csv"
            with open(responses, "w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=(
                    "listener_id", "case_id", "preferred_clip",
                    "naturalness_clip1", "pronunciation_clip1", "prosody_clip1",
                    "naturalness_clip2", "pronunciation_clip2", "prosody_clip2", "notes",
                ))
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": "case_01",
                        "preferred_clip": "clip1",
                        "naturalness_clip1": "4",
                        "naturalness_clip2": "2",
                    }
                )
                writer.writerow(
                    {
                        "case_id": "case_02",
                        "preferred_clip": "tie",
                        "prosody_clip1": "5",
                    }
                )

            rows = summarize_responses(responses, answer_key)

        by_system = {row["system"]: row for row in rows}
        self.assertEqual(by_system["A"]["preference_n"], 2)
        self.assertEqual(by_system["A"]["ties"], 1)
        self.assertEqual(by_system["A"]["preference_share"], "0.750")
        self.assertEqual(by_system["A"]["naturalness_mean"], "4.00")
        self.assertEqual(by_system["B"]["naturalness_mean"], "2.00")
        self.assertEqual(by_system["B"]["prosody_mean"], "5.00")

    @staticmethod
    def _write_cases(directory, cases):
        path = Path(directory) / "cases.jsonl"
        with open(path, "w", encoding="utf-8") as destination:
            for case in cases:
                destination.write(json.dumps(case, ensure_ascii=False) + "\n")
        return path

    @staticmethod
    def _write_manifest(directory, system, cases):
        system_dir = Path(directory) / system
        system_dir.mkdir()
        manifest_path = system_dir / "manifest.csv"
        with open(manifest_path, "w", encoding="utf-8", newline="") as destination:
            fields = (
                "case_id",
                "category",
                "text",
                "audio_path",
                "generation_seconds",
                "audio_seconds",
            )
            writer = csv.DictWriter(destination, fieldnames=fields)
            writer.writeheader()
            for case in cases:
                audio_name = f"{case['id']}.wav"
                (system_dir / audio_name).write_bytes(b"wav")
                writer.writerow(
                    {
                        "case_id": case["id"],
                        "category": case["category"],
                        "text": case["text"],
                        "audio_path": audio_name,
                    }
                )
        return manifest_path
