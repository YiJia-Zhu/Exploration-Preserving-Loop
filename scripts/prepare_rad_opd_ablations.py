"""Prepare four paired RAD-OPD quick runs using the saved teacher responses."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ep_loop.config import load_config, project_relative_path


def select_short_questions(rows, teacher_logs, max_new_tokens):
    expected = {row['id']: row['problem_sha256'] for row in rows}
    by_hash = {fingerprint: question for question, fingerprint in expected.items()}
    if len(expected) != len(rows) or len(by_hash) != len(rows):
        raise ValueError('Training questions must have unique IDs and prompt hashes')
    responses = defaultdict(dict)
    for path in teacher_logs:
        with path.open() as stream:
            for line in stream:
                response = json.loads(line)
                source_id = response['id']
                fingerprint = response['problem_sha256']
                if source_id in expected and expected[source_id] != fingerprint:
                    raise ValueError(f'Incompatible teacher prompt for {source_id}')
                question = by_hash.get(fingerprint)
                if question is None:
                    continue
                sample = response['sample']
                if sample in responses[question] or not 0 <= sample < 4 or response['seed'] != 42 + sample:
                    raise ValueError(f'Incompatible teacher sample for {question}/{sample}')
                responses[question][sample] = response
    short_ids = set()
    for question in expected:
        samples = responses[question]
        if set(samples) != {0, 1, 2, 3}:
            raise ValueError(f'Incomplete teacher samples for {question}')
        hits = sum(row['correct'] and row['reached_eos'] and row['response_tokens'] <= max_new_tokens
                   for row in samples.values())
        if hits >= 2:
            short_ids.add(question)
    return short_ids


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def prepare(output):
    template = ROOT / 'configs/rad_opd_ablation_quick.json'
    config = load_config(template)
    dataset = ROOT / config['data']['train_path']
    export = json.loads(dataset.with_name('export_report.json').read_text())
    payload = dataset.read_bytes()
    if hashlib.sha256(payload).hexdigest() != export['output_sha256']:
        raise ValueError('The expanded DAPO data does not match its export report')
    lines = payload.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    teacher_logs = (
        ROOT / 'ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/teacher_responses.jsonl',
        ROOT / 'ep_loop_runs/rad_opd_screening_128/teacher_responses.jsonl',
        ROOT / 'ep_loop_runs/rad_opd_screening_256/teacher_responses.jsonl',
    )
    cap = config['rollout']['max_new_tokens']
    short_ids = select_short_questions(rows, teacher_logs, cap)
    draws = config['optimization']['updates'] * config['rollout']['prompts_per_batch']
    if len(short_ids) < draws:
        raise ValueError(f'Need {draws} short-budget questions, found {len(short_ids)}')

    short_path = output / 'short_train.jsonl'
    short_path.write_bytes(b''.join(line for row, line in zip(rows, lines, strict=True) if row['id'] in short_ids))
    short_data = dict(train_path=project_relative_path(short_path, ROOT), expected_examples=len(short_ids))
    variants = {
        'A': dict(distillation=dict(teacher_steering_weight=0.25)),
        'B': dict(data=short_data),
        'C': dict(distillation=dict(forward_kl_weight=0.10)),
        'A+B': dict(data=short_data, distillation=dict(teacher_steering_weight=0.25)),
    }
    for label, overrides in variants.items():
        write_json(output / f'{label}.json', dict(extends=os.path.relpath(template, output),
                   run_name=f'rad_opd_ablation_{label}', **overrides))
    write_json(output / 'plan.json', dict(
        variants=variants, max_new_tokens=cap, original_questions=len(rows), short_questions=len(short_ids),
        original_prompt_ids=[row['id'] for row in rows[:draws]],
        short_prompt_ids=[row['id'] for row in rows if row['id'] in short_ids][:draws],
    ))
    print(f'Prepared A, B, C and A+B; {len(short_ids)}/{len(rows)} short-budget questions.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prepare(args.output.resolve())
