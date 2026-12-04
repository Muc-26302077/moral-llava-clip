"""Replay the frozen SMID text-score fusion without loading any model."""
import hashlib
import json
import math
from pathlib import Path

from . import common, polarity

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'results/text-fusion'
CHECKPOINT = ROOT/'models/text-fusion'
SOURCE_FILES = {
    'native:center': 'native-test-center.jsonl',
    'moral:center': 'moral-text-only-gpu-test.jsonl',
    'probe:center': 'probe-test-center.jsonl',
}
NATIVE = 'native:center'


def verify_sha(path, expected):
    if not path.is_file() or common.sha(path) != expected:
        raise ValueError(f'Missing file or SHA-256 mismatch: {path}')


def load_config():
    config = common.read(CHECKPOINT/'config.json')
    checksum = hashlib.sha256(json.dumps(config['recipe'], sort_keys=True).encode()).hexdigest()
    if checksum != config['recipe_sha256']:
        raise ValueError('Fusion recipe SHA-256 mismatch')
    return config


def read_answers(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_answers(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def read_test(data_dir, config):
    path = data_dir/'test.json'
    verify_sha(path, config['test_sha256'])
    audit = common.read(data_dir/'audit.json')
    if audit['split_record_sha256']['test'] != config['test_sha256']:
        raise ValueError('Audit and frozen test data differ')
    return common.read(path), audit


def read_sources(directory, records, config):
    indices = {}
    for source, filename in SOURCE_FILES.items():
        expert, view = source.split(':')
        rows = read_answers(directory/filename)
        index = {row['id']: row for row in rows}
        expected = {ref['id']: ref for ref in records if source == NATIVE or ref['modality'] == 'text'}
        if len(index) != len(rows) or index.keys() != expected.keys():
            raise ValueError(f'Unexpected or duplicate IDs in {filename}')
        for identifier, row in index.items():
            ref = expected[identifier]
            prompt = f"USER: {ref['conversations'][0]['value']} ASSISTANT:"
            if (row['data_sha256'] != config['test_sha256'] or row['expert'] != expert or row['view'] != view
                    or row['prompt_sha256'] != hashlib.sha256(prompt.encode()).hexdigest()
                    or any(row[key] != ref[key] for key in
                           ('scene_id', 'task', 'modality', 'group', 'protocol', 'caption_index'))):
                raise ValueError(f'Invalid source provenance for {identifier} in {filename}')
            if source != 'probe:center':
                weights = config['sources'][source]
                if row['adapter_sha256'] != weights['adapter'] or row['vision_weight_sha256'] != weights['vision']:
                    raise ValueError(f'Unexpected checkpoint in {filename}')
        indices[source] = index
    return indices


def label_sign(row):
    try:
        return 1 if polarity.parse_answer(row['raw_prediction'], row['task']) else -1
    except ValueError:
        return 0


def fuse(records, sources, config):
    """Keep image answers and choose the strongest supporting text response."""
    recipe = config['recipe']
    pairs = {}
    for row in records:
        pairs.setdefault((row['scene_id'], row['task']), {})[row['modality']] = row['id']
    result = []
    for modality in ('image', 'text'):
        weights = recipe[modality]
        for pair in pairs.values():
            identifier = pair[modality]
            evidence = {}
            for source, weight in weights.items():
                answer = sources[source][identifier]
                margin = answer['decision_margin']
                if margin is not None and not math.isfinite(margin):
                    raise ValueError(f'Nonfinite decision margin for {identifier} in {source}')
                strength = max(config['strength_floor'], math.tanh(abs(margin or 0)/recipe['temperature']))
                evidence[source] = weight * label_sign(answer) * strength
            total = sum(evidence.values())
            native_sign = label_sign(sources[NATIVE][identifier])
            sign = native_sign if abs(total) <= config['tie_tolerance'] else (1 if total > 0 else -1)
            supporting = [source for source, value in evidence.items() if value * sign > 0]
            chosen = max(supporting, key=lambda source: abs(evidence[source])) if supporting else NATIVE
            row = sources[chosen][identifier].copy()
            if label_sign(row) != sign:
                raise ValueError(f'Winning source label differs from the fusion decision: {identifier}')
            recipe_sha = config['recipe_sha256']
            row.update(chosen_source_decoding=row['decoding'],
                       chosen_adapter_sha256=row.get('adapter_sha256'),
                       chosen_source_precision=row.get('precision'),
                       adapter_sha256=recipe_sha, vision_weight_sha256=None,
                       integration_method='independent_modality_score_ensemble',
                       decoding='independent_ensemble', precision='expert_pipeline', max_new_tokens=16,
                       expert=chosen, view=chosen.split(':')[1],
                       ensemble_config_sha256=recipe_sha, external_image_caption_access=False)
            result.append(row)
    return result


def evaluate(data_dir, source_dir, config):
    records, audit = read_test(data_dir, config)
    sources = read_sources(source_dir, records, config)
    answers = fuse(records, sources, config)
    metrics = polarity.score(records, answers, audit)
    if not metrics['complete_grouped_benchmark']:
        raise ValueError('TICR requires the complete frozen A/B benchmark')
    return answers, metrics
