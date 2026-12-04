"""Collect the three frozen inference sources for the SMID text-fusion release."""
from contextlib import redirect_stdout
import platform
import sys
import time

import torch
import torch.nn.functional as F
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModel, AutoProcessor, AutoTokenizer, LlavaForConditionalGeneration
from transformers import __version__ as transformers_version

from . import common, polarity, text_fusion as fusion
from .moralclip_integration import install_vision_tower, validate_adapter_metadata
from .pipeline import resolve_base
from .polarity_runtime import inputs_for_records
from .train import configure_processor

ADAPTERS = {'native': 'original-tower', 'moral': 'moralclip-llava-polarity'}
BATCH_SIZE = 8
MAX_NEW_TOKENS = 16
MAX_LENGTH = 2048
SEEDS = (43, 44, 45)


def load_expert(expert, base, moralclip, adapter):
    processor = AutoProcessor.from_pretrained(adapter, local_files_only=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        base, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True, device_map={'': 'cuda'},
    )
    vision_sha = None
    if expert == 'moral':
        integration = install_vision_tower(model, processor, moralclip)
        validate_adapter_metadata(common.read(adapter/'training_metadata.json'), integration)
        vision_sha = integration['weight_sha256']
    count = configure_processor(processor, model.config, padding_side='left')
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    model.config.use_cache = True
    return model, processor, count, vision_sha


def decision_tokens(tokenizer):
    specs = {}
    for task, pair in polarity.ANSWERS.items():
        negative, positive = [tokenizer.encode(' '+pair[sign], add_special_tokens=False)
                              for sign in (False, True)]
        index = next(i for i, (a, b) in enumerate(zip(negative, positive)) if a != b)
        specs[task] = negative[:index], negative[index], positive[index]
    return specs


@torch.inference_mode()
def generate(model, processor, count, rows):
    specs = decision_tokens(processor.tokenizer)
    for offset in range(0, len(rows), BATCH_SIZE):
        batch = rows[offset:offset+BATCH_SIZE]
        inputs = inputs_for_records(processor, batch)
        expected = [count if row['modality'] == 'image' else 0 for row in batch]
        if (inputs['input_ids'] == model.config.image_token_index).sum(dim=1).tolist() != expected:
            raise ValueError('Incorrect expanded image token count')
        width = inputs['input_ids'].shape[1]
        if width + MAX_NEW_TOKENS > MAX_LENGTH:
            raise ValueError('Prompt exceeds the frozen context budget')
        inputs = {key: tensor.to('cuda', dtype=torch.bfloat16) if tensor.is_floating_point()
                  else tensor.to('cuda') for key, tensor in inputs.items()}
        decoded = model.generate(
            **inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
            return_dict_in_generate=True, output_scores=True,
            pad_token_id=processor.tokenizer.pad_token_id, eos_token_id=processor.tokenizer.eos_token_id,
        )
        tokens = decoded.sequences[:, width:]
        responses = processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for i, (row, response, generated) in enumerate(zip(batch, responses, tokens.tolist(), strict=True)):
            prefix, negative, positive = specs[row['task']]
            margin = None
            if len(decoded.scores) > len(prefix) and generated[:len(prefix)] == prefix:
                logits = decoded.scores[len(prefix)][i]
                margin = float((logits[positive].float()-logits[negative].float()).item())
            answer = polarity.format_prediction(row, response)
            answer['decision_margin'] = margin
            yield answer
        if offset+BATCH_SIZE >= len(rows) or (offset//BATCH_SIZE+1) % 12 == 0:
            print(f'{min(offset+BATCH_SIZE, len(rows))}/{len(rows)} responses', flush=True)


def llava_answers(expert, rows, base, moralclip, config):
    model_key = f'{expert}:center'
    adapter = fusion.ROOT/'models'/ADAPTERS[expert]
    weights = config['sources'][model_key]
    model, processor, count, vision_sha = load_expert(expert, base, moralclip, adapter)
    if vision_sha != weights['vision']:
        raise ValueError(f'Unexpected vision checkpoint for {model_key}')
    for row in generate(model, processor, count, rows):
        row.update(expert=expert, view='center', adapter_sha256=weights['adapter'],
                   vision_weight_sha256=vision_sha, decoding='free', precision='bf16',
                   data_sha256=config['test_sha256'], max_new_tokens=MAX_NEW_TOKENS)
        yield row


@torch.inference_mode()
def probe_answers(path, rows, refs, config):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
    captions = list(dict.fromkeys(refs[row['id']]['caption'] for row in rows))
    indices = {caption: i for i, caption in enumerate(captions)}
    pieces = []
    for start in range(0, len(captions), 64):
        tokens = tokenizer(captions[start:start+64], padding=True, truncation=True, max_length=192,
                           return_tensors='pt').to('cuda')
        hidden = model(**tokens).last_hidden_state.float()
        mask = tokens['attention_mask'][..., None]
        pieces.append(F.normalize((hidden*mask).sum(1)/mask.sum(1).clamp(min=1), dim=-1))
    embeddings = torch.cat(pieces)*8

    tasks = tuple(polarity.TASKS)
    scores = []
    for seed in SEEDS:
        classifier = torch.nn.Sequential(
            torch.nn.Linear(768, 256), torch.nn.LayerNorm(256), torch.nn.GELU(),
            torch.nn.Dropout(.18), torch.nn.Linear(256, len(tasks)),
        ).to('cuda').eval()
        classifier.load_state_dict(load_file(fusion.CHECKPOINT/f'text-probe-{seed}.safetensors'), strict=True)
        scores.append(classifier(embeddings).tolist())

    for row in rows:
        i = indices[refs[row['id']]['caption']]
        j = tasks.index(row['task'])
        margin = sum(score[i][j] for score in scores)/len(scores)
        answer = polarity.format_prediction(row, polarity.ANSWERS[row['task']][margin >= 0])
        answer.update(decision_margin=margin, view='center', expert='probe',
                      decoding='binary_head', data_sha256=config['test_sha256'])
        yield answer


class RunLog:
    def __init__(self, log, terminal):
        self.log = log
        self.terminal = terminal

    def write(self, value):
        self.terminal.write(value)
        return self.log.write(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def collect(args, config, output):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('The frozen GPU workflow requires a CUDA device with BF16 support')
    references, _ = fusion.read_test(args.data_dir, config)
    rows = polarity.load_records(args.data_dir/'test.json', args.image_root, require_targets=False)
    text_rows = [row for row in rows if row['modality'] == 'text']
    base, base_checks = resolve_base(args.base_model, offline=True)
    for expert, directory in ADAPTERS.items():
        fusion.verify_sha(fusion.ROOT/'models'/directory/'adapter_model.safetensors',
                          config['sources'][f'{expert}:center']['adapter'])
    fusion.verify_sha(args.moralclip_model/'model.safetensors', config['sources']['moral:center']['vision'])
    mpnet_files = common.read(fusion.ROOT/'models/sources.json')['mpnet']['files']
    for name, checksum in mpnet_files.items():
        fusion.verify_sha(args.mpnet_model/name, checksum)
    for seed in SEEDS:
        name = f'text-probe-{seed}.safetensors'
        fusion.verify_sha(fusion.CHECKPOINT/name, config['sources']['probe:center'][name])

    output.mkdir()
    timings = {}
    with (output.parent/'inference.log').open('x', encoding='utf-8') as log:
        with redirect_stdout(RunLog(log, sys.stdout)):
            for key, records in (('native:center', rows), ('moral:center', text_rows)):
                start = time.monotonic()
                print(f'{key}: {len(records)} rows, batch size {BATCH_SIZE}', flush=True)
                expert = key.split(':')[0]
                fusion.write_answers(output/fusion.SOURCE_FILES[key],
                                     llava_answers(expert, records, base, args.moralclip_model, config))
                torch.cuda.empty_cache()
                timings[key] = time.monotonic()-start
            start = time.monotonic()
            print(f'probe:center: {len(text_rows)} rows', flush=True)
            fusion.write_answers(output/fusion.SOURCE_FILES['probe:center'],
                                 probe_answers(args.mpnet_model, text_rows,
                                               {row['id']: row for row in references}, config))
            timings['probe:center'] = time.monotonic()-start
    common.write_new(output.parent/'gpu.json', {
        'device': torch.cuda.get_device_name(), 'cuda': torch.version.cuda, 'torch': torch.__version__,
        'transformers': transformers_version, 'python': platform.python_version(), 'processes': 1,
        'batch_size': BATCH_SIZE, 'max_length': MAX_LENGTH, 'max_new_tokens': MAX_NEW_TOKENS,
        'precision': 'bf16', 'base_weight_checks': base_checks, 'source_models': config['sources'],
        'mpnet_files': mpnet_files, 'seconds': timings,
    })
