"""Reproduce the frozen text-fusion experiment with archived or fresh answers."""
import argparse
from pathlib import Path

from moral_llava import common, text_fusion as fusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('archive', 'gpu'))
    parser.add_argument('--output', required=True, type=Path, help='New directory for answers and metrics')
    parser.add_argument('--data-dir', type=Path, default=fusion.ROOT/'data/polarity-v1')
    parser.add_argument('--image-root', type=Path, default=fusion.ROOT/'data/raw/SMID_moralclip')
    parser.add_argument('--base-model', type=Path, default=fusion.ROOT/'models/base/llava')
    parser.add_argument('--moralclip-model', type=Path, default=fusion.ROOT/'models/base/moralclip')
    parser.add_argument('--mpnet-model', type=Path, default=fusion.ROOT/'models/base/mpnet')
    args = parser.parse_args()
    config = fusion.load_config()
    args.output.mkdir(parents=True, exist_ok=False)

    if args.mode == 'archive':
        for relative, checksum in config['archive_sha256'].items():
            fusion.verify_sha(fusion.ARCHIVE/relative, checksum)
        sources = fusion.ARCHIVE/'sources'
    else:
        from moral_llava.text_fusion_gpu import collect
        sources = args.output/'sources'
        collect(args, config, sources)

    answers, metrics = fusion.evaluate(args.data_dir, sources, config)
    reference = fusion.read_answers(fusion.ARCHIVE/'answers.jsonl')
    expected = common.read(fusion.ARCHIVE/'metrics.json')
    exact_match = answers == reference and metrics == expected
    if args.mode == 'archive' and not exact_match:
        raise ValueError('Replayed answers or metrics differ from the archived experiment')
    reference_labels = {row['id']: row['prediction'] for row in reference}
    changed = [row['id'] for row in answers if row['prediction'] != reference_labels[row['id']]]

    fusion.write_answers(args.output/'answers.jsonl', answers)
    common.write_new(args.output/'metrics.json', metrics)
    report = {
        'mode': args.mode,
        'data_sha256': config['test_sha256'],
        'recipe_sha256': config['recipe_sha256'],
        'answer_count': len(answers),
        'answers_and_metrics_match_archive': exact_match,
        'changed_label_ids': changed,
        'source_sha256': {name: common.sha(sources/name) for name in fusion.SOURCE_FILES.values()},
    }
    common.write_new(args.output/'run.json', report)
    macro = metrics['overall']['primary_macro']
    print(f"{args.mode}: {len(answers)} answers, {macro['pairs']} pairs, TICR {macro['ticr']:.2%}, "
          f"image {macro['image_accuracy']:.2%}, text {macro['text_accuracy']:.2%}, "
          f"joint {macro['joint_accuracy']:.2%}; label changes vs archive: {len(changed)}")


if __name__ == '__main__':
    main()
