"""Filter the local DAPO pool, then extend the original RAD-OPD teacher selection."""

import argparse
from contextlib import ExitStack
from fcntl import LOCK_EX, LOCK_NB, flock
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ep_loop.data import normalize_record, prompt_ids, read_jsonl
from ep_loop.evaluation_data import exclude_evaluation_overlaps, normalized_problem_text

BENCHMARKS = Path('data/rad_opd_benchmarks')
OUTPUT = Path('ep_loop_runs/rad_opd_screening_128')
PUBLISHED = Path('data/rad_opd')
ORIGINAL_TEACHER_LOG = Path('ep_loop_runs/rad_opd_dapo_teacher_filter_20261129/teacher_responses.jsonl')
TARGET = 128
DAPO_SOURCE = Path('data/dapo_formal/train.jsonl')
BENCHMARK_SOURCES = {
    'MATH-500': ('MATH-500/test.jsonl', 'problem', 500),
    'AIME2024': ('AIME2024/*.parquet', 'Problem', 30),
    'AIME2025': ('AIME2025/*/*.jsonl', 'question', 30),
    'AIME2026': ('AIME2026/*/*.parquet', 'problem', 30),
    'OlympiadBench': ('OlympiadBench/OlympiadBench/*/*.parquet', 'question', 8476),
    'amc23': ('amc23/*.parquet', 'question', 40),
}
MODE = ('fixed', 4, 1.0)
SEEDS = (42, 43, 44, 45)
SETTINGS = dict(temperature=1.0, top_p=1.0, max_new_tokens=16384)
DAPO_ANSWER_INSTRUCTION = 'Remember to put your answer on its own line after "Answer:".'


def write_file(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode()


def write_report(path, payload):
    write_file(path, (json.dumps(payload, ensure_ascii=False, indent=2) + '\n').encode())


def question_key(record):
    prompt = '\n'.join(message['content'] for message in record['messages'])
    return normalized_problem_text(prompt.rstrip().removesuffix(DAPO_ANSWER_INSTRUCTION))


def legacy_rows():
    rows = read_jsonl(OUTPUT / 'teacher_correct.jsonl')
    records = [normalize_record(row) for row in rows]
    if (len(records) != 45 or len({row['id'] for row in records}) != 45
            or len({question_key(row) for row in records}) != 45):
        raise ValueError('Expected 45 original rows with unique IDs and prompts')
    return records


def benchmark_rows():
    from pyarrow.parquet import read_table

    for name, (pattern, field, expected) in BENCHMARK_SOURCES.items():
        records = []
        for path in sorted(BENCHMARKS.glob(pattern)):
            rows = (read_jsonl(path) if path.suffix == '.jsonl'
                    else read_table(path, columns=[field]).to_pylist())
            for index, row in enumerate(rows):
                problem = row[field]
                if not isinstance(problem, str) or not problem.strip():
                    raise ValueError(f'Empty benchmark problem at {path}:{index + 1}')
                records.append(dict(id=f'{name}/{path.stem}/{index + 1}', problem=problem))
        if len(records) != expected:
            raise ValueError(f'{name} has {len(records)} problems, expected {expected}')
        yield name, records


def prepare():
    original = legacy_rows()
    source = read_jsonl(DAPO_SOURCE)
    benchmarks = dict(benchmark_rows())
    evaluation = [row for rows in benchmarks.values() for row in rows]
    eligible, pool_audit = exclude_evaluation_overlaps(source, evaluation)
    _, original_audit = exclude_evaluation_overlaps(original, evaluation)
    write_file(OUTPUT / 'decontaminated_pool.jsonl', jsonl(eligible))
    report = dict(evaluation_counts={name: len(rows) for name, rows in benchmarks.items()},
                  original_rows=len(original), original_matches=original_audit['matches'],
                  source_rows=len(source), remaining_rows=len(eligible),
                  matching_method=pool_audit['method'], pool_matches=pool_audit['matches'])
    write_report(OUTPUT / 'exclusion_report.json', report)
    print(f'DAPO: {len(source)} → {len(eligible)}; original overlaps: {original_audit["matches"]}', flush=True)


def read_responses(stream):
    completed = {}
    while line := stream.readline():
        if not line.endswith(b'\n'):
            stream.seek(-len(line), os.SEEK_CUR)
            stream.truncate()
            break
        row = json.loads(line)
        key = row['id'], row['sample']
        if key in completed:
            raise ValueError(f'Duplicate response {key}')
        completed[key] = row
    return completed


def screening_pool():
    from ep_loop.inference import integer_answer

    history = [normalize_record(row) for row in read_jsonl(OUTPUT / 'candidates.jsonl')]
    historical_hashes = {row['problem_sha256'] for row in history}
    historical_questions = {question_key(row) for row in history}
    rows = [row for row in read_jsonl(OUTPUT / 'decontaminated_pool.jsonl')
            if row['problem_sha256'] not in historical_hashes and integer_answer(row['answer']) is not None]
    random.Random(42).shuffle(rows)
    groups = {}
    for row in rows:
        key = question_key(row)
        if key not in historical_questions:
            groups.setdefault(key, []).append(row)
    unique_rows = [group[0] for group in groups.values()
                   if len({integer_answer(row['answer']) for row in group}) == 1]
    return unique_rows, len(rows)


def screen(gpu, output, pool, needed, *, save_accepted=True):
    from transformers import AutoTokenizer

    from ep_loop.config import load_config
    from ep_loop.fastpath.actor import VllmActor
    from ep_loop.gpu_resources import require_idle_gpus
    from ep_loop.inference import verify_integer_response
    from ep_loop.observability import RunLogger
    from scripts.evaluate_stage_distillation import evaluation_responses

    tokenizer_config = load_config('configs/rad_opd_top16.json')['model']
    model = tokenizer_config['path']
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    accepted, screened = [], 0
    with (output / 'teacher_responses.jsonl').open('a+b') as stream:
        flock(stream.fileno(), LOCK_EX | LOCK_NB)
        stream.seek(0)
        completed = read_responses(stream)
        with RunLogger(output / 'screen.events.jsonl', output / 'screen.console.log', 'teacher_filter') as observer:
            pending_records = []
            with ExitStack() as engines:
                actor = None
                for record in pool:
                    ids = prompt_ids(tokenizer, record, tokenizer_config['enable_thinking'],
                                     tokenizer_config['repair_template_newlines'])
                    if not 0 < len(ids) <= 1024:
                        continue
                    pending_records.append((record, ids))
                    if len(pending_records) < 2:
                        continue
                    jobs = []
                    for candidate, input_ids in pending_records:
                        for sample, seed in enumerate(SEEDS):
                            key = (candidate['id'], sample)
                            if key not in completed:
                                jobs.append((candidate, sample, seed, input_ids))
                            else:
                                saved = completed[key]
                                if (saved['problem_sha256'], saved['seed']) != (candidate['problem_sha256'], seed):
                                    raise ValueError(f'Incompatible saved response {key}')
                    if jobs and actor is None:
                        require_idle_gpus([gpu])
                        actor = engines.enter_context(VllmActor(
                            model, str(gpu), output / 'screen.engine.log', loops=4,
                            policy='fixed', max_model_len=1024 + SETTINGS['max_new_tokens'],
                            memory_fraction=0.90, python_bin='ep_loop_envs/vllm026/bin/python',
                            attention_backend='FLASHINFER'))
                        runtime = actor.runtime
                        if (runtime['vllm_version'] != '0.26.0+cu129' or not runtime['native_fixed_student']
                                or runtime.get('speculative_config') is not None):
                            raise RuntimeError(f'Unexpected teacher runtime {runtime}')
                    if jobs:
                        for candidate, sample, seed, response in evaluation_responses(
                                actor, 'vllm', MODE, jobs, SETTINGS, observer):
                            text = tokenizer.decode(response.token_ids)
                            verdict = verify_integer_response(text, candidate['answer'], candidate['messages'])
                            row = dict(id=candidate['id'], problem_sha256=candidate['problem_sha256'],
                                       sample=sample, seed=seed, text=text, response_tokens=len(response.token_ids),
                                       reached_eos=response.reached_eos, **verdict)
                            stream.write(jsonl([row]))
                            stream.flush()
                            completed[candidate['id'], sample] = row
                    for candidate, _ in pending_records:
                        correct = sum(completed[candidate['id'], sample]['correct'] for sample in range(len(SEEDS)))
                        if correct >= 2:
                            accepted.append(candidate)
                        screened += 1
                    pending_records.clear()
                    if save_accepted:
                        write_file(output / 'new_teacher_correct.jsonl', jsonl(accepted))
                    print(f'Screened {screened}, accepted {len(accepted)}/{needed}', flush=True)
                    if len(accepted) >= needed:
                        return accepted[:needed]
    raise RuntimeError(f'Only {len(accepted)} candidates passed screening')


def validate_export(rows, target, expected_matches):
    if (len(rows) != target or len({row['id'] for row in rows}) != target
            or len({question_key(row) for row in rows}) != target):
        raise ValueError(f'Expected {target} unique screened records, found {len(rows)} rows')
    evaluation = [row for _, problems in benchmark_rows() for row in problems]
    _, overlap = exclude_evaluation_overlaps(rows, evaluation)
    if overlap['matches'] != expected_matches:
        raise ValueError(f'Unexpected evaluation overlap in the merged dataset: {overlap["matches"]}')
    return overlap['matches']


def canonical_training_rows(rows):
    records = [normalize_record(row) for row in rows]
    legacy_hashes = {row['problem_sha256'] for row in records if row['id'].isdecimal()}
    source = {row['problem_sha256']: row for row in read_jsonl(DAPO_SOURCE)
              if row['problem_sha256'] in legacy_hashes} if legacy_hashes else {}
    aliases = {}
    for row in records:
        old_id = row['id']
        if old_id.isdecimal():
            match = source.get(row['problem_sha256'])
            if match is None or (match['messages'], match['answer']) != (row['messages'], row['answer']):
                raise ValueError(f'Original DAPO ID cannot be verified for row {old_id}')
            row['id'] = aliases[old_id] = match['id']
        if str(UUID(row['id'])) != row['id']:
            raise ValueError(f'Expected a canonical DAPO UUID, found {row["id"]}')
    return records, aliases


def export(policy):
    audit = json.loads((OUTPUT / 'exclusion_report.json').read_text())
    old = OUTPUT / 'teacher_correct.jsonl'
    original = legacy_rows()
    legacy_match_ids = {row['train_id'] for row in audit['original_matches']}
    original_bytes = old.read_bytes()
    original_lines = original_bytes.splitlines(keepends=True)
    retained = [row for row in original if policy == 'keep' or row['id'] not in legacy_match_ids]
    retained_ids = {row['id'] for row in retained}
    prefix = b''.join(line for line, row in zip(original_lines, original) if row['id'] in retained_ids)
    added = read_jsonl(OUTPUT / 'new_teacher_correct.jsonl')[:TARGET - len(retained)]
    merged = retained + added
    if policy == 'keep' and prefix != original_bytes:
        raise ValueError('Original 45 rows changed during export')
    expected_matches = audit['original_matches'] if policy == 'keep' else []
    remaining_matches = validate_export(merged, TARGET, expected_matches)
    payload = prefix + jsonl(added)
    write_file(OUTPUT / 'train.jsonl', payload)
    write_report(OUTPUT / 'export_report.json', dict(rows=len(merged), retained_original_rows=len(retained),
                 added_rows=len(added), unique_normalized_questions=len(merged),
                 legacy_overlap_policy=policy, legacy_overlaps=audit['original_matches'],
                 remaining_evaluation_matches=remaining_matches,
                 original_sha256=hashlib.sha256(original_bytes).hexdigest(),
                 output_sha256=hashlib.sha256(payload).hexdigest()))


def screened_candidates(logs, fingerprints):
    screened = {}
    for path in logs:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                ident, sample = row['id'], row['sample']
                samples = screened.setdefault(ident, set())
                if (fingerprints.get(ident) != row['problem_sha256'] or sample not in range(len(SEEDS))
                        or sample in samples or row['seed'] != SEEDS[sample]):
                    raise ValueError(f'Incompatible previous screening response: {path} {ident}/{sample}')
                samples.add(sample)
    if any(samples != set(range(len(SEEDS))) for samples in screened.values()):
        raise ValueError('The prior screening logs have incomplete candidates')
    return screened


def publication_metadata(train_count, short_count):
    counts = {'train.jsonl': train_count, 'short_train.jsonl': short_count}
    updates = {}
    for path in Path('configs').glob('rad_opd*.json'):
        text = path.read_text()
        data = json.loads(text).get('data', {})
        for name, count in counts.items():
            if data.get('train_path') != str(PUBLISHED / name) or 'expected_examples' not in data:
                continue
            old_count = data['expected_examples']
            if old_count not in (None, count):
                pattern = rf'("train_path"\s*:\s*"{re.escape(str(PUBLISHED / name))}"\s*,\s*"expected_examples"\s*:\s*){old_count}\b'
                text, replaced = re.subn(pattern, lambda match: f'{match[1]}{count}', text)
                if replaced != 1:
                    raise ValueError(f'Cannot update the training count in {path}')
                updates[path] = text.encode()
    readme = PUBLISHED / 'README.md'
    text = readme.read_text()
    for name, count in counts.items():
        pattern = rf'(\[{re.escape(name)}\]\({re.escape(name)}\) \| )\d+( \|)'
        text, replaced = re.subn(pattern, lambda match: f'{match[1]}{count}{match[2]}', text)
        if replaced != 1:
            raise ValueError(f'Cannot update the documented count for {name}')
    updates[readme] = text.encode()
    readme = Path('README.md')
    text = re.sub(r'都读取 \d+ 道正确性筛选题', f'都读取 {train_count} 道正确性筛选题', readme.read_text())
    text = re.sub(r'\[\d+ 道训练题\]\(data/rad_opd/train.jsonl\)',
                  f'[{train_count} 道训练题](data/rad_opd/train.jsonl)', text)
    text = re.sub(r'\[\d+ 道 4K 短题\]\(data/rad_opd/short_train.jsonl\)',
                  f'[{short_count} 道 4K 短题](data/rad_opd/short_train.jsonl)', text)
    updates[readme] = text.encode()
    return updates


def extend(gpu, target, output):
    from scripts.prepare_rad_opd_ablations import select_short_questions

    source = PUBLISHED / 'train.jsonl'
    short = PUBLISHED / 'short_train.jsonl'
    report_path = PUBLISHED / 'export_report.json'
    saved_report = report_path.read_bytes()
    report = json.loads(saved_report)
    original_count = report['rows']
    current_train, current_short = source.read_bytes(), short.read_bytes()
    lines = current_train.splitlines(keepends=True)[:original_count]
    prefix = b''.join(lines)
    source_hash = hashlib.sha256(prefix).hexdigest()
    if (len(lines) != original_count or not prefix.endswith(b'\n') or report['output_sha256'] != source_hash
            or report['remaining_evaluation_matches'] != []):
        raise ValueError('Published training data does not match its verified prefix')
    if target < original_count:
        raise ValueError(f'Target {target} is below the published count {original_count}')
    if target == original_count:
        if current_train != prefix or hashlib.sha256(current_short).hexdigest() != report.get('short_output_sha256'):
            raise ValueError('Published training or short data does not match the export report')
        print(f'Already verified {original_count} training rows and {report["short_rows"]} short rows', flush=True)
        return
    original = [json.loads(line) for line in lines]
    validate_export(original, original_count, [])

    past_logs = []
    for path in sorted(OUTPUT.parent.glob('rad_opd_screening_*/teacher_responses.jsonl')):
        count = path.parent.name.removeprefix('rad_opd_screening_')
        if count.isdecimal() and int(count) <= original_count:
            past_logs.append(path)
    short_ids = select_short_questions(original, [ORIGINAL_TEACHER_LOG, *past_logs], 4096)
    short_prefix = b''.join(line for row, line in zip(original, lines, strict=True) if row['id'] in short_ids)
    if not current_short.startswith(short_prefix):
        raise ValueError('Published short data does not match the verified ordered subset')

    pool, _ = screening_pool()
    fingerprints = {row['id']: row['problem_sha256'] for row in pool}
    screened = screened_candidates(past_logs, fingerprints)
    used_questions = {question_key(row) for row in original}
    pending = [row for row in pool if row['id'] not in screened and question_key(row) not in used_questions]
    needed = target - len(original)
    if len(pending) < needed:
        raise ValueError(f'Only {len(pending)} eligible candidates remain for {needed} new rows')
    print(f'{len(original)} retained, {len(screened)} previously screened expansion candidates skipped, '
          f'{len(pending)} remaining candidates, {needed} new passes needed; '
          f'next candidate {pending[0]["id"]}', flush=True)
    added, aliases = canonical_training_rows(screen(gpu, output, pending, needed, save_accepted=False))
    if aliases:
        raise ValueError('Expansion candidates must already use their original DAPO UUIDs')
    remaining_matches = validate_export(original + added, target, [])
    added_short_ids = select_short_questions(added, [output / 'teacher_responses.jsonl'], 4096)
    payload = prefix + jsonl(added)
    short_payload = short_prefix + jsonl([row for row in added if row['id'] in added_short_ids])
    short_count = len(short_ids) + len(added_short_ids)
    if (report_path.read_bytes() != saved_report or source.read_bytes() != current_train
            or short.read_bytes() != current_short or current_train not in (prefix, payload)
            or current_short not in (short_prefix, short_payload)):
        raise ValueError('The published dataset changed during screening')
    updates = publication_metadata(target, short_count)
    write_file(source, payload)
    write_file(short, short_payload)
    for path, content in updates.items():
        write_file(path, content)
    write_report(report_path, dict(
        rows=target, retained_original_rows=len(original), added_rows=len(added),
        short_rows=short_count, retained_short_rows=len(short_ids), added_short_rows=len(added_short_ids),
        unique_normalized_questions=target, remaining_evaluation_matches=remaining_matches,
        legacy_id_map='legacy_id_map.json',
        original_sha256=source_hash, output_sha256=hashlib.sha256(payload).hexdigest(),
        short_original_sha256=hashlib.sha256(short_prefix).hexdigest(),
        short_output_sha256=hashlib.sha256(short_payload).hexdigest()))
    print(f'Verified {target} training rows and {short_count} short rows in {PUBLISHED}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest='action', required=True)
    action.add_parser('prepare')
    screen_cli = action.add_parser('screen')
    screen_cli.add_argument('--gpu', type=int, default=0)
    extend_cli = action.add_parser('extend')
    extend_cli.add_argument('--gpu', type=int, default=0)
    extend_cli.add_argument('--target', type=int, required=True)
    export_cli = action.add_parser('export')
    export_cli.add_argument('--legacy-overlap', choices=('keep', 'exclude'), required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.action == 'prepare':
        prepare()
    elif args.action == 'screen':
        audit = json.loads((OUTPUT / 'exclusion_report.json').read_text())
        needed = TARGET - audit['original_rows'] + len(audit['original_matches'])
        pool, initial_count = screening_pool()
        print(f'Teacher candidate pool: {initial_count} → {len(pool)} unique questions', flush=True)
        screen(args.gpu, OUTPUT, pool, needed)
    elif args.action == 'extend':
        if args.target <= TARGET:
            extend_cli.error(f'--target must exceed {TARGET}')
        output = OUTPUT.with_name(f'rad_opd_screening_{args.target}')
        output.mkdir(exist_ok=True)
        with (OUTPUT / 'extend.lock').open('a') as lock:
            flock(lock.fileno(), LOCK_EX | LOCK_NB)
            extend(args.gpu, args.target, output)
    else:
        export(args.legacy_overlap)


if __name__ == '__main__':
    main()
