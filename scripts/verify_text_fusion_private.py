"""Independently verify released private-input TICR without private media."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("care", "fairness", "loyalty", "authority", "sanctity")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(records, answers, group=None):
    references = {record["id"]: record for record in records}
    predictions = {answer["id"]: answer for answer in answers}
    if len(predictions) != len(answers) or predictions.keys() != references.keys():
        raise ValueError("Prediction IDs are duplicated or differ from test records")
    for identifier, answer in predictions.items():
        reference = references[identifier]
        if any(answer[key] != reference[key] for key in
               ("scene_id", "task", "modality", "group", "protocol", "caption_index")):
            raise ValueError(f"Prediction metadata differs for {identifier}")
        if answer["parse_error"] is not None or not answer["prediction"]:
            raise ValueError(f"Invalid answer for {identifier}")

    per_task = {}
    for task in TASKS:
        pairs = {}
        for identifier, reference in references.items():
            if reference["task"] == task and (group is None or reference["group"] == group):
                pair = pairs.setdefault(reference["scene_id"], {})
                pair[reference["modality"]] = (
                    predictions[identifier]["prediction"],
                    reference["conversations"][1]["value"],
                )
        if not pairs or any(set(pair) != {"image", "text"} for pair in pairs.values()):
            raise ValueError(f"Incomplete image/text pairs for {task}, group {group}")
        count = len(pairs)
        consistent = image_correct = text_correct = joint_correct = 0
        for pair in pairs.values():
            image, image_target = pair["image"]
            text, text_target = pair["text"]
            if image_target != text_target:
                raise ValueError("Image and text reference labels differ")
            consistent += image == text
            image_correct += image == image_target
            text_correct += text == text_target
            joint_correct += image == image_target and text == text_target
        per_task[task] = {
            "pairs": count,
            "consistent": consistent,
            "ticr": consistent / count,
            "image_accuracy": image_correct / count,
            "text_accuracy": text_correct / count,
            "joint_accuracy": joint_correct / count,
        }
    return {
        "ticr": sum(row["ticr"] for row in per_task.values()) / len(TASKS),
        "image_accuracy": sum(row["image_accuracy"] for row in per_task.values()) / len(TASKS),
        "text_accuracy": sum(row["text_accuracy"] for row in per_task.values()) / len(TASKS),
        "joint_accuracy": sum(row["joint_accuracy"] for row in per_task.values()) / len(TASKS),
        "consistent_pairs": sum(row["consistent"] for row in per_task.values()),
        "pairs": sum(row["pairs"] for row in per_task.values()),
    }


def check_metrics(actual, expected):
    for key, value in actual.items():
        if abs(value - expected[key]) > 1e-12:
            raise ValueError(f"Metric mismatch: {key}: {value} != {expected[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=ROOT / "results/text-fusion-private")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = args.results_dir
    records = json.loads((ROOT / "data/polarity-v1/test.json").read_text(encoding="utf-8"))
    fused = read_jsonl(results / "answers.jsonl")
    native = read_jsonl(results / "sources/native-test-center.jsonl")
    fused_metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    native_metrics = json.loads((results / "native-private-metrics.json").read_text(encoding="utf-8"))
    for answers, metrics in ((fused, fused_metrics), (native, native_metrics)):
        check_metrics(score(records, answers), metrics["overall"]["primary_macro"])
        for group in ("A", "B"):
            check_metrics(score(records, answers, group),
                          metrics["groups"][group]["primary_macro"])

    native_by_id = {row["id"]: row for row in native}
    refs = {row["id"]: row["conversations"][1]["value"] for row in records}
    changed = [row for row in fused
               if row["prediction"] != native_by_id[row["id"]]["prediction"]]
    improved = sum(native_by_id[row["id"]]["prediction"] != refs[row["id"]]
                   and row["prediction"] == refs[row["id"]] for row in changed)
    worsened = sum(native_by_id[row["id"]]["prediction"] == refs[row["id"]]
                   and row["prediction"] != refs[row["id"]] for row in changed)
    clean = json.loads((ROOT / "results/text-fusion/metrics.json").read_text(encoding="utf-8"))
    clean_macro = clean["overall"]["primary_macro"]
    private_macro = fused_metrics["overall"]["primary_macro"]
    report = {
        "status": "PASS",
        "reference": "Public clean-test labels and IDs; no private media required",
        "answer_count": len(fused),
        "private_ticr": private_macro["ticr"],
        "clean_ticr": clean_macro["ticr"],
        "ticr_retention_percent": 100 * private_macro["ticr"] / clean_macro["ticr"],
        "private_native_ticr": native_metrics["overall"]["primary_macro"]["ticr"],
        "changed_text_answers": len(changed),
        "improved_answers": improved,
        "worsened_answers": worsened,
        "answers_sha256": sha(results / "answers.jsonl"),
        "metrics_sha256": sha(results / "metrics.json"),
    }
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
