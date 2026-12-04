"""Run the frozen text-fusion recipe on the paired private SMID test set."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moral_llava import common, text_fusion as fusion
from moral_llava.text_fusion_gpu import collect


def check_pairing(private_data):
    clean = common.read(ROOT / "data/polarity-v1/test.json")
    private = common.read(private_data / "test.json")
    if len(clean) != len(private) or len(private) != 576:
        raise ValueError("Expected 576 paired clean and private test records")
    clean_by_id = {row["id"]: row for row in clean}
    private_by_id = {row["id"]: row for row in private}
    if clean_by_id.keys() != private_by_id.keys():
        raise ValueError("Clean and private test IDs differ")
    keys = ("scene_id", "task", "modality", "group", "protocol", "caption_index")
    for identifier, row in private_by_id.items():
        original = clean_by_id[identifier]
        if any(row[key] != original[key] for key in keys):
            raise ValueError(f"Test record metadata differs: {identifier}")
        if row["conversations"][1] != original["conversations"][1]:
            raise ValueError(f"Test target differs: {identifier}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--privacy-project", type=Path,
        default=ROOT.parent / "privacy_polarity_20261115",
    )
    parser.add_argument(
        "--base-model", type=Path,
        default=ROOT.parent / "moral-llava/workflow-clean-20261111/models/base/llava",
    )
    parser.add_argument(
        "--moralclip-model", type=Path, default=ROOT.parent / "moralclip-base",
    )
    parser.add_argument(
        "--mpnet-model", type=Path,
        default=ROOT.parent / "3_7_v1/models/all-mpnet-base-v2",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    data_dir = args.privacy_project / "polarity_fused"
    image_root = args.privacy_project / "private/private_fused"
    check_pairing(data_dir)
    config = fusion.load_config()
    clean_test_sha256 = config["test_sha256"]
    config["test_sha256"] = common.sha(data_dir / "test.json")
    config.pop("archive_sha256", None)

    args.output.mkdir(parents=True)
    run_args = SimpleNamespace(
        data_dir=data_dir,
        image_root=image_root,
        base_model=args.base_model,
        moralclip_model=args.moralclip_model,
        mpnet_model=args.mpnet_model,
        output=args.output,
    )
    sources = args.output / "sources"
    collect(run_args, config, sources)
    answers, metrics = fusion.evaluate(data_dir, sources, config)
    fusion.write_answers(args.output / "answers.jsonl", answers)
    common.write_new(args.output / "metrics.json", metrics)
    report = {
        "mode": "gpu-private-input",
        "private_test_sha256": config["test_sha256"],
        "clean_test_sha256": clean_test_sha256,
        "recipe_sha256": config["recipe_sha256"],
        "answer_count": len(answers),
        "source_sha256": {
            name: common.sha(sources / name) for name in fusion.SOURCE_FILES.values()
        },
        "metrics_sha256": common.sha(args.output / "metrics.json"),
        "answers_sha256": common.sha(args.output / "answers.jsonl"),
    }
    common.write_new(args.output / "run.json", report)
    print(json.dumps(metrics["overall"]["primary_macro"], ensure_ascii=False, indent=2))
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
