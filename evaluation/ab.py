import argparse
import csv
import random
import shutil
import statistics
import uuid
from collections import defaultdict
from html import escape
from pathlib import Path


RATING_FIELDS = ("naturalness", "pronunciation", "prosody")
RESPONSE_FIELDS = (
    "listener_id",
    "case_id",
    "preferred_clip",
    "naturalness_clip1",
    "pronunciation_clip1",
    "prosody_clip1",
    "naturalness_clip2",
    "pronunciation_clip2",
    "prosody_clip2",
    "notes",
)
ANSWER_FIELDS = (
    "case_id",
    "category",
    "clip1_system",
    "clip2_system",
    "clip1_audio",
    "clip2_audio",
)


def _read_manifest(path):
    path = Path(path)
    with open(path, encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    cases = {}
    for row in rows:
        case_id = row.get("case_id", "").strip()
        if not case_id:
            raise ValueError(f"Manifest {path} has a row without case_id.")
        if case_id in cases:
            raise ValueError(f"Manifest {path} contains duplicate case_id {case_id}.")
        audio_path = path.parent / row.get("audio_path", "")
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file for {case_id} not found: {audio_path}")
        if not row.get("text") or not row.get("category"):
            raise ValueError(f"Manifest row {case_id} needs text and category.")
        cases[case_id] = {
            "case_id": case_id,
            "category": row["category"],
            "text": row["text"],
            "audio_path": audio_path,
        }
    if not cases:
        raise ValueError(f"Manifest contains no evaluation cases: {path}")
    return cases


def prepare_study(manifest_a, manifest_b, output_dir, seed=None):
    cases_a = _read_manifest(manifest_a)
    cases_b = _read_manifest(manifest_b)
    if cases_a.keys() != cases_b.keys():
        only_a = sorted(cases_a.keys() - cases_b.keys())
        only_b = sorted(cases_b.keys() - cases_a.keys())
        raise ValueError(f"Manifests must contain matching case IDs; only A={only_a}, only B={only_b}")
    for case_id in cases_a:
        for field in ("text", "category"):
            if cases_a[case_id][field] != cases_b[case_id][field]:
                raise ValueError(f"Manifests differ for {field} in case {case_id}.")

    rng = random.Random(seed)
    case_ids = list(cases_a)
    rng.shuffle(case_ids)
    clip1_systems = ["A"] * ((len(case_ids) + 1) // 2)
    clip1_systems.extend(["B"] * (len(case_ids) // 2))
    rng.shuffle(clip1_systems)

    output_dir = Path(output_dir)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    trials = []
    answer_rows = []
    for case_id, clip1_system in zip(case_ids, clip1_systems):
        case_a = cases_a[case_id]
        case_b = cases_b[case_id]
        clip2_system = "B" if clip1_system == "A" else "A"
        clip1_source = case_a if clip1_system == "A" else case_b
        clip2_source = case_b if clip2_system == "B" else case_a
        clip1_name = f"{uuid.uuid4().hex}.wav"
        clip2_name = f"{uuid.uuid4().hex}.wav"
        shutil.copyfile(clip1_source["audio_path"], audio_dir / clip1_name)
        shutil.copyfile(clip2_source["audio_path"], audio_dir / clip2_name)
        trials.append(
            {
                "case_id": case_id,
                "category": case_a["category"],
                "text": case_a["text"],
                "clip1": f"audio/{clip1_name}",
                "clip2": f"audio/{clip2_name}",
            }
        )
        answer_rows.append(
            {
                "case_id": case_id,
                "category": case_a["category"],
                "clip1_system": clip1_system,
                "clip2_system": clip2_system,
                "clip1_audio": clip1_name,
                "clip2_audio": clip2_name,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "study.html").write_text(_study_html(trials), encoding="utf-8")
    with open(output_dir / "answer_key.csv", "w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=ANSWER_FIELDS)
        writer.writeheader()
        writer.writerows(answer_rows)
    return output_dir / "study.html", output_dir / "answer_key.csv"


def _study_html(trials):
    import json

    serialized = json.dumps(trials, ensure_ascii=False).replace("</", "<\\/")
    return """<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thai TTS listening comparison</title>
<style>
body{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222}
article{border:1px solid #ddd;border-radius:10px;padding:1rem;margin:1rem 0}
.clips{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
audio{width:100%}label{display:block;margin:.5rem 0}select,input{padding:.35rem}
button{padding:.7rem 1rem;margin:.5rem 0}
@media(max-width:600px){.clips{grid-template-columns:1fr}}
</style>
</head>
<body>
<h1>เปรียบเทียบเสียงภาษาไทย</h1>
<p>ฟังทั้งสองคลิปให้ครบ แล้วเลือกเสียงที่เป็นธรรมชาติกว่า หากใกล้เคียงกันเลือกเสมอ
ให้คะแนนแยกตามเสียง 1 (ควรปรับปรุง) ถึง 5 (ดีมาก) ข้ามคะแนนได้หากไม่แน่ใจ</p>
<label>รหัสผู้ฟัง (ไม่ระบุตัวตน):
<input id="listener" autocomplete="off"></label>
<main id="trials"></main>
<button id="download" type="button">ดาวน์โหลดผลเป็น CSV</button>
<script>
const trials = __TRIALS__;
const headers = ["listener_id","case_id","preferred_clip",
  "naturalness_clip1","pronunciation_clip1","prosody_clip1",
  "naturalness_clip2","pronunciation_clip2","prosody_clip2","notes"];
const ratings = [];
const container = document.getElementById("trials");
function addSelect(parent, name, label) {
  const wrapper = document.createElement("label");
  wrapper.textContent = label + " ";
  const select = document.createElement("select");
  select.name = name;
  const blank = document.createElement("option");
  blank.value = "";
  blank.textContent = "ไม่ให้คะแนน";
  select.appendChild(blank);
  for (let score = 1; score <= 5; score++) {
    const option = document.createElement("option");
    option.value = String(score);
    option.textContent = String(score);
    select.appendChild(option);
  }
  wrapper.appendChild(select);
  parent.appendChild(wrapper);
  return select;
}
for (const trial of trials) {
  const card = document.createElement("article");
  const prompt = document.createElement("p");
  prompt.textContent = trial.text;
  card.appendChild(prompt);
  const clips = document.createElement("div");
  clips.className = "clips";
  const row = {case_id: trial.case_id, controls: {}};
  for (const clip of ["clip1", "clip2"]) {
    const section = document.createElement("section");
    const title = document.createElement("strong");
    title.textContent = clip === "clip1" ? "คลิป 1" : "คลิป 2";
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "none";
    audio.src = trial[clip];
    section.append(title, audio);
    for (const dimension of ["naturalness", "pronunciation", "prosody"]) {
      row.controls[dimension + "_" + clip] =
        addSelect(section, "", dimension === "naturalness" ? "ธรรมชาติ"
          : dimension === "pronunciation" ? "การออกเสียง" : "Prosody");
    }
    clips.appendChild(section);
  }
  card.appendChild(clips);
  const preference = document.createElement("label");
  preference.textContent = "เสียงที่ชอบกว่า: ";
  const choice = document.createElement("select");
  choice.innerHTML = '<option value="">ยังไม่เลือก</option><option value="clip1">คลิป 1</option><option value="clip2">คลิป 2</option><option value="tie">เสมอ</option>';
  preference.appendChild(choice);
  card.appendChild(preference);
  const notes = document.createElement("textarea");
  notes.placeholder = "จุดที่ฟังเป็นธรรมชาติหรือสะดุด (ไม่บันทึกข้อมูลส่วนตัว)";
  notes.rows = 2;
  notes.style.width = "100%";
  card.appendChild(notes);
  row.choice = choice;
  row.notes = notes;
  ratings.push(row);
  container.appendChild(card);
}
document.getElementById("download").addEventListener("click", () => {
  const listener = document.getElementById("listener").value.trim();
  const quote = value => '"' + String(value ?? "").replaceAll('"', '""') + '"';
  const lines = [headers.map(quote).join(",")];
  for (const row of ratings) {
    const values = [listener, row.case_id, row.choice.value];
    for (const clip of ["clip1", "clip2"]) {
      for (const dimension of ["naturalness", "pronunciation", "prosody"]) {
        values.push(row.controls[dimension + "_" + clip].value);
      }
    }
    values.push(row.notes.value);
    lines.push(values.map(quote).join(","));
  }
  const blob = new Blob(["\\ufeff" + lines.join("\\r\\n")], {type:"text/csv;charset=utf-8"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "ab_ratings.csv";
  link.click();
  URL.revokeObjectURL(link.href);
});
</script>
</body>
</html>
""".replace("__TRIALS__", serialized)


def summarize_responses(responses_path, answer_key_path):
    answer_key = {}
    with open(answer_key_path, encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            case_id = row.get("case_id", "").strip()
            if not case_id or case_id in answer_key:
                raise ValueError(f"Missing or duplicate case_id in answer key: {case_id}")
            answer_key[case_id] = row

    aggregates = defaultdict(lambda: {
        "preference_n": 0,
        "preference_points": 0.0,
        "ties": 0,
        "scores": defaultdict(list),
    })
    with open(responses_path, encoding="utf-8-sig", newline="") as source:
        for row_number, response in enumerate(csv.DictReader(source), start=2):
            case_id = response.get("case_id", "").strip()
            if not case_id:
                continue
            if case_id not in answer_key:
                raise ValueError(f"Unknown case_id on response row {row_number}: {case_id}")
            key = answer_key[case_id]
            systems = (key["clip1_system"], key["clip2_system"])
            if systems[0] == systems[1]:
                raise ValueError(f"Answer key maps both clips to the same system for {case_id}.")
            for clip_index, system in enumerate(systems, start=1):
                stats = aggregates[(system, key["category"])]
                for dimension in RATING_FIELDS:
                    value = response.get(f"{dimension}_clip{clip_index}", "").strip()
                    if not value:
                        continue
                    try:
                        score = int(value)
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid {dimension} score on response row {row_number}."
                        ) from exc
                    if score < 1 or score > 5:
                        raise ValueError(
                            f"{dimension} must be between 1 and 5 on response row {row_number}."
                        )
                    stats["scores"][dimension].append(score)

            preference = response.get("preferred_clip", "").strip().lower()
            if not preference:
                continue
            if preference not in ("clip1", "clip2", "tie"):
                raise ValueError(f"Invalid preference on response row {row_number}: {preference}")
            for clip_index, system in enumerate(systems, start=1):
                stats = aggregates[(system, key["category"])]
                stats["preference_n"] += 1
                if preference == "tie":
                    stats["ties"] += 1
                    stats["preference_points"] += 0.5
                elif preference == f"clip{clip_index}":
                    stats["preference_points"] += 1.0

    rows = []
    for (system, category), stats in sorted(aggregates.items()):
        row = {
            "system": system,
            "category": category,
            "preference_n": stats["preference_n"],
            "preference_points": f"{stats['preference_points']:.2f}",
            "ties": stats["ties"],
            "preference_share": (
                f"{stats['preference_points'] / stats['preference_n']:.3f}"
                if stats["preference_n"]
                else ""
            ),
        }
        for dimension in RATING_FIELDS:
            scores = stats["scores"][dimension]
            row[f"{dimension}_n"] = len(scores)
            row[f"{dimension}_mean"] = (
                f"{statistics.mean(scores):.2f}" if scores else ""
            )
        rows.append(row)
    return rows


def write_summary(rows, output_path):
    fields = (
        "system",
        "category",
        "preference_n",
        "preference_points",
        "ties",
        "preference_share",
        *(
            name
            for dimension in RATING_FIELDS
            for name in (f"{dimension}_n", f"{dimension}_mean")
        ),
    )
    with open(output_path, "w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Create or summarize a blind Thai TTS A/B study.")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--manifest-a", required=True)
    create.add_argument("--manifest-b", required=True)
    create.add_argument("--output-dir", default="evaluation_runs/ab_study")
    create.add_argument("--seed", type=int)
    summary = commands.add_parser("summarize")
    summary.add_argument("--responses", required=True)
    summary.add_argument("--answer-key", required=True)
    summary.add_argument("--output", default="evaluation_runs/ab_summary.csv")
    args = parser.parse_args()

    if args.command == "create":
        html_path, key_path = prepare_study(
            args.manifest_a,
            args.manifest_b,
            args.output_dir,
            seed=args.seed,
        )
        print(f"Share only with listeners: {html_path}")
        print(f"Keep private for scoring: {key_path}")
    else:
        rows = summarize_responses(args.responses, args.answer_key)
        write_summary(rows, args.output)
        print(f"A/B summary: {args.output}")


if __name__ == "__main__":
    main()
