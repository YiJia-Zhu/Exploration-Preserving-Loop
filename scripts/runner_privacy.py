#!/usr/bin/env python3
"""Minimal privacy-preserving runner exporter and bidirectional translation tool.

This script lives only in the main research repository (never exported to the
runner repository). It builds a minimal, anonymized runtime snapshot for
untrusted remote GPU servers and provides reversible translation helpers for
configs, commands, logs, tracebacks, and downloaded run directories.
"""

import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tokenize


RESEARCH_REPO = 'YiJia-Zhu/Exploration-Preserving-Loop'
RUNNER_REMOTE = f'https://github.com/{RESEARCH_REPO}-runner.git'
MAIN_PACKAGE = 'ep_loop'
PUBLIC_PACKAGE = 'rtcore'

# Exact minimal runtime file allowlist (42 reachable package modules + license +
# 13 entry scripts + 4 requirement files). Research/analysis/test/doc files are
# never exported.
MODULE_MAP = {
    'ep_loop/__init__.py': 'rtcore/__init__.py',
    'ep_loop/backends.py': 'rtcore/models.py',
    'ep_loop/cache.py': 'rtcore/kv_buf.py',
    'ep_loop/checkpointing.py': 'rtcore/ckpt_io.py',
    'ep_loop/config.py': 'rtcore/cfg.py',
    'ep_loop/cpu_runtime.py': 'rtcore/cpu_env.py',
    'ep_loop/data.py': 'rtcore/dataset.py',
    'ep_loop/evaluation_data.py': 'rtcore/eval_io.py',
    'ep_loop/execution.py': 'rtcore/dispatch.py',
    'ep_loop/gpu_resources.py': 'rtcore/gpu_info.py',
    'ep_loop/hf_rollout.py': 'rtcore/hf_gen.py',
    'ep_loop/huginn.py': 'rtcore/alt_arch.py',
    'ep_loop/inference.py': 'rtcore/decode.py',
    'ep_loop/observability.py': 'rtcore/telemetry.py',
    'ep_loop/ouro.py': 'rtcore/base_arch.py',
    'ep_loop/ragged.py': 'rtcore/route_kv.py',
    'ep_loop/ragged_aware.py': 'rtcore/alt_obj.py',
    'ep_loop/repetition.py': 'rtcore/dup_guard.py',
    'ep_loop/reproducibility.py': 'rtcore/seeds.py',
    'ep_loop/rltt.py': 'rtcore/pg_obj.py',
    'ep_loop/selection.py': 'rtcore/schedule.py',
    'ep_loop/teacher_screening.py': 'rtcore/filter_io.py',
    'ep_loop/fastpath/__init__.py': 'rtcore/engine/__init__.py',
    'ep_loop/fastpath/actor.py': 'rtcore/engine/worker_rpc.py',
    'ep_loop/fastpath/checkpoints.py': 'rtcore/engine/ckpt_mgr.py',
    'ep_loop/fastpath/evaluation.py': 'rtcore/engine/periodic_eval.py',
    'ep_loop/fastpath/inference.py': 'rtcore/engine/fast_decode.py',
    'ep_loop/fastpath/parallel.py': 'rtcore/engine/sharding.py',
    'ep_loop/fastpath/ra_training.py': 'rtcore/engine/train_m3.py',
    'ep_loop/fastpath/readout.py': 'rtcore/engine/head_sel.py',
    'ep_loop/fastpath/residency.py': 'rtcore/engine/offload.py',
    'ep_loop/fastpath/rlt_actor.py': 'rtcore/engine/dyn_rpc.py',
    'ep_loop/fastpath/entropy_exit.py': 'rtcore/engine/score_gate.py',
    'ep_loop/fastpath/rlt_rollout.py': 'rtcore/engine/dyn_gen.py',
    'ep_loop/fastpath/rlt_server.py': 'rtcore/engine/dyn_srv.py',
    'ep_loop/fastpath/rltt_training.py': 'rtcore/engine/train_m4.py',
    'ep_loop/fastpath/rollout.py': 'rtcore/engine/gen_batch.py',
    'ep_loop/fastpath/speculation.py': 'rtcore/engine/draft_cfg.py',
    'ep_loop/fastpath/verl_training.py': 'rtcore/engine/train_m12.py',
    'ep_loop/fastpath/vllm_ouro.py': 'rtcore/engine/serve_arch_v1.py',
    'ep_loop/fastpath/vllm_ouro_v026.py': 'rtcore/engine/serve_arch_v2.py',
    'ep_loop/fastpath/vllm_server.py': 'rtcore/engine/serve_srv.py',
    'ep_loop/fastpath/vllm_worker.py': 'rtcore/engine/serve_ext.py',
}

SCRIPT_MAP = {
    'scripts/__init__.py': 'scripts/__init__.py',
    'scripts/baselines.sh': 'scripts/run_jobs.sh',
    'scripts/train_stage_distillation.py': 'scripts/run_train.py',
    'scripts/train_ragged_aware.py': 'scripts/run_train_m3.py',
    'scripts/train_rltt.py': 'scripts/run_train_m4.py',
    'scripts/evaluate_stage_distillation.py': 'scripts/run_eval.py',
    'scripts/evaluate_fastpath.py': 'scripts/run_eval_fast.py',
    'scripts/evaluate_benchmark_suite.py': 'scripts/run_bench.py',
    'scripts/evaluate_plain.py': 'scripts/run_plain.py',
    'scripts/evaluate_frontier.py': 'scripts/run_curve.py',
    'scripts/evaluate_paired_blocks.py': 'scripts/run_blocks.py',
    'scripts/screen_rad_opd_candidates.py': 'scripts/run_filter_m1.py',
    'scripts/screen_loopopd_data.py': 'scripts/run_filter_m2.py',
    'scripts/install_vllm026.sh': 'scripts/setup_serve_env.sh',
}

ASSET_MAP = {
    'requirements-core.txt': 'requirements-core.txt',
    'requirements-pilot.txt': 'requirements-pilot.txt',
    'requirements-stage.txt': 'requirements-stage.txt',
    'requirements-vllm026.txt': 'requirements-vllm026.txt',
    'ep_loop/fastpath/vendor/LICENSE.txt': 'rtcore/engine/vendor/LICENSE.txt',
}

FILE_MAP = {**MODULE_MAP, **SCRIPT_MAP, **ASSET_MAP}

# Dotted Python module name mapping derived from MODULE_MAP + SCRIPT_MAP.
def _path_to_dotted(path_str):
    path = PurePosixPath(path_str)
    if path.name == '__init__.py':
        return '.'.join(path.parts[:-1])
    return '.'.join(path.with_suffix('').parts)


DOTTED_MODULE_MAP = {
    _path_to_dotted(src): _path_to_dotted(dst)
    for src, dst in {**MODULE_MAP, **SCRIPT_MAP}.items()
    if src.endswith('.py')
}

# Bijective symbol / identifier / env-var / RPC / label mapping.
# Serialized JSON config keys and checkpoint tensor formats remain compatible
# with the main repo.
SYMBOL_MAP = {
    # Project & method labels
    'Exploration-Preserving-Loop': 'runtime-pkg',
    'RAD-OPD': 'mode-m1',
    'LoopOPD': 'mode-m2',
    'Ragged-aware': 'mode-m3',
    'Ragged KV': 'dyn-kv',
    '原生 Ouro KV': 'base-kv',
    'Dense 4-Loop': 'grp_d4',
    'HF_RAD_OPD': 'MODE_M1',
    'HF_RAGGED_AWARE': 'MODE_M3',
    'HF_RLTT': 'MODE_M4',
    'RLTT': 'mode-m4',
    # Classes & Engines
    'OuroOPDEngine': 'TrainerEngineM12',
    'OuroRAEngine': 'TrainerEngineM3',
    'OuroRLTTEngine': 'TrainerEngineM4',
    'OuroBackend': 'ModelAdapter',
    'HuginnBackend': 'AltModelAdapter',
    'RaggedKVCache': 'DynRouteCache',
    'ReplayRoundKV': 'StepRouteKV',
    'RltActor': 'DynWorkerClient',
    'VllmActor': 'ServeWorkerClient',
    'OuroWorkerExtension': 'ServeWorkerExt',
    'EPLoopOuroForCausalLM': 'RtCustomCausalLM',
    # Functions & variables
    'validate_rad_opd': 'check_cfg_m1',
    'validate_ra_config': 'check_cfg_m3',
    'validate_rltt_config': 'check_cfg_m4',
    'opd_forward': 'step_forward_m12',
    'ra_forward': 'step_forward_m3',
    'rltt_forward': 'step_forward_m4',
    'train_ra_batch': 'update_batch_m3',
    'train_rltt_batch': 'update_batch_m4',
    'sampled_ragged_states': 'sample_route_states',
    'sample_training_threshold': 'resolve_step_tau',
    'reached_native_threshold': 'check_stop_cdf',
    'replay_trace': 'run_route_replay',
    'rollout_trace': 'run_route_decode',
    'generate_rlt_rollouts': 'collect_dyn_rollouts',
    'student_topk_reverse_kl': 'topk_rkl_loss',
    'reverse_kl': 'rkl_loss',
    'rad_pass_metrics': 'pass_k_metrics',
    'rad_eval': 'dyn_eval_flag',
    'ouro_evaluation_group': 'eval_group_label',
    'native_ouro_exits': 'base_exit_steps',
    'poisson_prior': 'depth_prior',
    'global_prior_kl': 'prior_reg_kl',
    'student_rlt_dtype': 'worker_dtype',
    'evaluate_ragged': 'eval_dyn_worker',
    'long_ragged_replay': 'long_replay_flag',
    'sample_dapo_candidates': 'sample_pool_items',
    'load_ouro': 'load_base_model',
    'tiny_ouro': 'tiny_base_model',
    'load_huginn': 'load_alt_model',
    'tiny_huginn': 'tiny_alt_model',
    'huginn_module': 'alt_arch_module',
    'opd_config': 'cfg_m12',
    'ra_config': 'cfg_m3',
    'rltt_config': 'cfg_m4',
    'opd_response_count': 'batch_item_count',
    # Model config attrs & RPC methods
    'ep_loop_student_policy': 'rt_student_policy',
    'ep_loop_readout_policy': 'rt_readout_policy',
    'ep_loop_teacher_trace': 'rt_ref_trace',
    'ep_loop_stop_threshold': 'rt_stop_tau',
    'ep_loop_native_threshold': 'rt_base_tau',
    'ep_loop_exit_head': 'rt_exit_head',
    'ep_loop_engine_ready': 'rt_worker_ready',
    'ep_begin_native_readout': 'rt_begin_base_readout',
    'ep_end_native_readout': 'rt_end_base_readout',
    'ep_begin_teacher_trace': 'rt_begin_ref_trace',
    'ep_end_teacher_trace': 'rt_end_ref_trace',
    'ep_start_trace': 'rt_start_trace',
    'ep_finish_trace': 'rt_finish_trace',
    'ep_load_weights': 'rt_load_weights',
    'ep_health': 'rt_health',
    '_ep_native_sample': '_rt_base_sample',
    '_ep_native_rows': '_rt_base_rows',
    '_ep_prefill_readout_mask': '_rt_prefill_mask',
    '_ep_teacher_original': '_rt_ref_orig',
    '_ep_teacher_output': '_rt_ref_out',
    '_ep_teacher_chunks': '_rt_ref_chunks',
    '_ep_depth_rows': '_rt_depth_rows',
    '_ep_trace_counts': '_rt_trace_counts',
    '_ep_progress_clock': '_rt_prog_clock',
    '_ep_weight_version': '_rt_w_ver',
    # Environment variables
    'EP_LOOP_CHECKPOINT_WRITE_LOCK': 'RT_CKPT_LOCK',
    'EP_LOOP_DEFER_OPTIMIZER_LOAD': 'RT_DEFER_OPT_LOAD',
    'EP_LOOP_RLT_DYNAMIC_SEQS': 'RT_DYN_SEQS',
    'EP_LOOP_LOG_TIMEZONE': 'RT_LOG_TZ',
    'EP_LOOP_PROGRESS': 'RT_PROGRESS',
    'EP_LOOP_TOKEN_PROGRESS': 'RT_TOK_PROGRESS',
    'EP_LOOP_PROGRESS_MIN_INTERVAL': 'RT_PROGRESS_INTERVAL',
    'EP_LOOP_STAGE_TIMESTAMPS': 'RT_STAGE_TS',
    'EP_LOOP_HEARTBEAT_SECONDS': 'RT_HEARTBEAT_SEC',
    'EP_LOOP_PARENT_SESSION_ID': 'RT_PARENT_SID',
    'BASELINE_GPU': 'JOB_GPU',
    'BASELINE_RUN_ROOT': 'JOB_OUT_ROOT',
    'BASELINE_CUDA_TOOLKIT': 'JOB_CUDA_DIR',
    'BASELINE_UPDATES': 'JOB_STEPS',
    'BASELINE_PROMPTS_PER_STEP': 'JOB_PROMPTS',
    'BASELINE_ROLLOUTS_PER_PROMPT': 'JOB_SAMPLES',
    'BASELINE_MAX_NEW_TOKENS': 'JOB_MAX_TOK',
    'BASELINE_SCREEN_CANDIDATES': 'JOB_FILTER_SRC',
    'BASELINE_RAD_OPD_CONFIG': 'JOB_CFG_M1',
    'BASELINE_RA_CONFIG': 'JOB_CFG_M3',
    'BASELINE_RLTT_CONFIG': 'JOB_CFG_M4',
    # Telemetry event names
    'rlt_model_load': 'dyn_load',
    'rlt_rollout_runtime': 'dyn_rt',
    'rlt_rollout_batch': 'dyn_batch',
    'rlt_rollout_ready': 'dyn_item',
    'rlt_rollout_batch_metrics': 'dyn_batch_stat',
    'rlt_engine_ready': 'dyn_srv_ready',
    'rlt_request_first_token': 'dyn_ttft',
    'rlt_batch_finished': 'dyn_srv_done',
    'loopopd_screening': 'filter_m2',
    # Lock & thread prefixes
    '/tmp/ep-loop-gpu': '/tmp/rt-gpu-',
    'ep-loop-log-heartbeat-': 'rt-hb-',
    'ep-loop-gpu-memory': 'rt-gpu-mem',
}

# Output directories, filenames, config paths, and runtime asset paths.
# Kept strictly bijective so remote runs can be converted back locally.
OUTPUT_PATH_MAP = {
    # Config & data paths
    'configs/rad_opd.json': 'configs/cfg_m1.json',
    'configs/rad_opd_quick.json': 'configs/cfg_m1_fast.json',
    'configs/loopopd.json': 'configs/cfg_m2.json',
    'configs/ragged_aware.json': 'configs/cfg_m3.json',
    'configs/rltt.json': 'configs/cfg_m4.json',
    'configs/default.json': 'configs/cfg_default.json',
    'data/rad_opd/short_train_8k.jsonl': 'data/pools/pool_8k.jsonl',
    'data/rad_opd/short_train.jsonl': 'data/pools/pool_4k.jsonl',
    'data/rad_opd/train.jsonl': 'data/pools/pool_full.jsonl',
    'data/rad_opd_benchmarks': 'data/benchmarks',
    'ep_loop_envs/vllm026': 'runtime_envs/vllm026',
    'ep_loop_runs/baselines/': 'runs/batch_',
    # Training & checkpoint artifacts
    'checkpoint.complete.json': 'ckpt.done.json',
    'run_config.json': 'ckpt_cfg.json',
    'sampling_state.pt': 'rng_state.pt',
    'training_state.pt': 'opt_state.pt',
    'launch_config.json': 'cfg_in.json',
    'resolved_config.json': 'cfg_resolved.json',
    'screen_config.json': 'cfg_filter.json',
    'data_report.json': 'data_meta.json',
    'metrics.jsonl': 'step_log.jsonl',
    'rollouts_rank0.jsonl': 'samples_r0.jsonl',
    'events_rank0.jsonl': 'trace_r0.jsonl',
    'console_rank0.log': 'stdout_r0.log',
    'rlt_rollout.log': 'dyn_gen.log',
    '.rlt_weights-': '.tmp_w-',
    # Evaluation & benchmark artifacts
    'teacher_responses.jsonl': 'ref_pred.jsonl',
    'screen.engine.log': 'filter.eng.log',
    'short_train_8k.jsonl': 'pool_8k.jsonl',
    'short_train.jsonl': 'pool_4k.jsonl',
    'input_manifest.json': 'items_meta.json',
    'server_command.json': 'srv_cmd.json',
    'questions.jsonl': 'items.jsonl',
    'responses.jsonl': 'pred.jsonl',
    'scores.jsonl': 'grade.jsonl',
    'settings.json': 'eval_cfg.json',
    'attempts.jsonl': 'runs_meta.jsonl',
    'summary.json': 'run_summary.json',
    '.summary.json': '.agg.json',
    '.events.jsonl': '.trace.jsonl',
    '.console.log': '.stdout.log',
    '.questions.jsonl': '.items.jsonl',
    '.engine.log': '.eng.log',
    'engine.log': 'eng.log',
}

# Directory / prefix mappings for checkpoints and benchmark mode subdirs.
DIR_TOKEN_MAP = {
    'checkpoints': 'ckpts',
    'update_': 'step_',
}

BENCH_MODE_MAP = {
    'static2': 'p1',
    'ragged': 'p2',
    'dense4': 'p3',
}

CLI_METHOD_MAP = {
    'RAD-OPD': 'm1',
    'LoopOPD': 'm2',
    'RA': 'm3',
    'RLTT': 'm4',
}

EXEC_MODE_MAP = {
    'hf_rad_opd': 'hf_m1',
    'hf_ragged_aware': 'hf_m3',
    'hf_rltt': 'hf_m4',
}

# Strict privacy audit regex: export FAILS if any exported filename or content
# matches any of these patterns.
PRIVATE_CONTENT = re.compile(
    rb'-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----'
    rb'|gh[pours]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,}'
    rb'|Exploration-Preserving-Loop|ep_loop|EP_LOOP|ep-loop'
    rb'|RAD-OPD|rad_opd|LoopOPD|loopopd|Ragged-aware|ragged_aware_training'
    rb'|(?<![A-Za-z0-9_])RLTT(?![A-Za-z0-9_])'
    rb'|(?<![A-Za-z0-9_])OPD(?![A-Za-z0-9_])'
    rb'|(?<![A-Za-z0-9_])RAD rollout'
    rb'|Ragged KV|\xe5\x8e\x9f\xe7\x94\x9f Ouro KV|Dense 4-Loop|\xe7\x94\xa8\xe6\xb3\x95'
    rb'|OuroOPDEngine|OuroRAEngine|OuroRLTTEngine|EPLoopOuroForCausalLM'
    rb'|RaggedKVCache|ReplayRoundKV|RltActor|VllmActor|OuroWorkerExtension'
    rb'|2610\.09013|2602\.10520|2610\.10623|jonwill8|InferMatrixLab|Rethinking OPD'
    rb'|vllm_rlt_v020_release_20261120|rad_opd_benchmarks|short_train_8k'
    rb'|/local_nvme/|/mnt/8T/|/home/(?:zhenning|xiegr)/'
    rb'|zhuyijia|129\.211\.14\.188|1\.15\.156\.186|YiJia-Zhu',
)

# Extra case-insensitive check for sensitive repo/identity strings.
PRIVATE_CONTENT_CI = re.compile(
    rb'exploration-preserving-loop|zhuyijia|yijia-zhu|rad-opd|loopopd|jonwill8|infermatrixlab',
    re.I,
)

RUNNER_IGNORE = '''/configs/
/data/
/models/
/audit/
/runtime_envs/
/*_envs/
/*_runs/
/runs/
/ckpts/
/checkpoints/
/logs/
.venv/
.cache/
__pycache__/
.env*
*.ckpt
*.pt
*.pth
*.safetensors
'''


def _assert_bijective(mapping, label):
    if len(set(mapping.values())) != len(mapping):
        seen = {}
        dups = []
        for k, v in mapping.items():
            if v in seen:
                dups.append((seen[v], k, v))
            seen[v] = k
        raise ValueError(f'Non-bijective {label}: {dups}')


def validate_mappings():
    _assert_bijective(FILE_MAP, 'FILE_MAP')
    _assert_bijective(DOTTED_MODULE_MAP, 'DOTTED_MODULE_MAP')
    _assert_bijective(SYMBOL_MAP, 'SYMBOL_MAP')
    _assert_bijective(OUTPUT_PATH_MAP, 'OUTPUT_PATH_MAP')
    _assert_bijective(BENCH_MODE_MAP, 'BENCH_MODE_MAP')
    _assert_bijective(CLI_METHOD_MAP, 'CLI_METHOD_MAP')


def build_word_translator(names):
    alternatives = '|'.join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    pattern = re.compile(rf'(?<![A-Za-z0-9_])(?:{alternatives})(?![A-Za-z0-9_])')
    return lambda text: pattern.sub(lambda match: names[match[0]], text)


def strip_python_comments_and_docstrings(source, filename='<string>'):
    """Remove all comments (except shebang/coding) and docstrings safely."""
    raw = source.encode('utf-8')
    tree = ast.parse(raw, filename=filename)
    docstring_ranges = set()
    sole_doc_exprs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                expr = node.body[0]
                rng = (expr.lineno, expr.col_offset, expr.end_lineno, expr.end_col_offset)
                docstring_ranges.add(rng)
                if not isinstance(node, ast.Module) and len(node.body) == 1:
                    sole_doc_exprs.add(rng)

    raw_lines = raw.splitlines(keepends=True)
    byte_offsets = [0]
    for line in raw_lines:
        byte_offsets.append(byte_offsets[-1] + len(line))

    def byte_idx(lineno, col_bytes):
        return byte_offsets[lineno - 1] + col_bytes

    spans = []
    for rng in docstring_ranges:
        start = byte_idx(rng[0], rng[1])
        end = byte_idx(rng[2], rng[3])
        replacement = b'pass' if rng in sole_doc_exprs else b''
        spans.append((start, end, replacement))

    for tok in tokenize.tokenize(io.BytesIO(raw).readline):
        if tok.type == tokenize.COMMENT:
            lineno, col_chars = tok.start
            if lineno == 1 and col_chars == 0 and tok.string.startswith('#!'):
                continue
            if lineno <= 2 and 'coding' in tok.string:
                continue
            line_text = raw_lines[lineno - 1].decode('utf-8')
            start = byte_offsets[lineno - 1] + len(line_text[:col_chars].encode('utf-8'))
            end = byte_offsets[tok.end[0] - 1] + len(raw_lines[tok.end[0] - 1].decode('utf-8')[:tok.end[1]].encode('utf-8'))
            spans.append((start, end, b''))

    spans.sort(key=lambda item: item[0], reverse=True)
    result = raw
    for start, end, repl in spans:
        result = result[:start] + repl + result[end:]

    cleaned_lines = [line.rstrip() for line in result.decode('utf-8').splitlines()]
    out = []
    blank = 0
    for line in cleaned_lines:
        if not line:
            blank += 1
            if blank <= 2:
                out.append('')
        else:
            blank = 0
            out.append(line)
    text = '\n'.join(out).strip('\n') + '\n'
    ast.parse(text, filename=filename)
    return text


def rewrite_python_imports(source, src_rel_path):
    """Rewrite absolute and relative imports for renamed modules using AST."""
    raw = source.encode('utf-8')
    tree = ast.parse(raw, filename=src_rel_path)
    src_pkg = list(PurePosixPath(src_rel_path).parts[:-1])
    dst_rel_path = FILE_MAP[src_rel_path]
    dst_pkg = list(PurePosixPath(dst_rel_path).parts[:-1])

    prefix_map = {
        'ep_loop': 'rtcore',
        'ep_loop.fastpath': 'rtcore.engine',
        **DOTTED_MODULE_MAP,
    }

    raw_lines = raw.splitlines(keepends=True)
    byte_offsets = [0]
    for line in raw_lines:
        byte_offsets.append(byte_offsets[-1] + len(line))

    def byte_idx(lineno, col_bytes):
        return byte_offsets[lineno - 1] + col_bytes

    edits = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            new_parts = []
            changed = False
            for alias in node.names:
                mapped = prefix_map.get(alias.name)
                if mapped is None and alias.name.startswith('ep_loop.'):
                    raise ValueError(f'Unmapped import {alias.name} in {src_rel_path}')
                target = mapped or alias.name
                if target != alias.name:
                    changed = True
                new_parts.append(f'{target} as {alias.asname}' if alias.asname else target)
            if changed:
                start = byte_idx(node.lineno, node.col_offset)
                end = byte_idx(node.end_lineno, node.end_col_offset)
                edits.append((start, end, ('import ' + ', '.join(new_parts)).encode('utf-8')))

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = src_pkg[:len(src_pkg) - node.level + 1]
                full = '.'.join(base + (node.module.split('.') if node.module else []))
                mapped = prefix_map.get(full)
                if mapped is not None:
                    mapped_parts = mapped.split('.')
                    rel_base = dst_pkg[:len(dst_pkg) - node.level + 1]
                    if mapped_parts[:len(rel_base)] == rel_base:
                        new_mod = '.'.join(mapped_parts[len(rel_base):])
                        new_level = node.level
                    else:
                        new_mod = mapped
                        new_level = 0
                else:
                    new_mod = node.module or ''
                    new_level = node.level
                new_aliases = []
                alias_changed = False
                for alias in node.names:
                    cand = f'{full}.{alias.name}' if full else alias.name
                    if cand in DOTTED_MODULE_MAP:
                        leaf = DOTTED_MODULE_MAP[cand].split('.')[-1]
                        if leaf != alias.name:
                            alias_changed = True
                        new_aliases.append(f'{leaf} as {alias.asname}' if alias.asname else leaf)
                    else:
                        new_aliases.append(f'{alias.name} as {alias.asname}' if alias.asname else alias.name)
                if new_mod != (node.module or '') or new_level != node.level or alias_changed:
                    start = byte_idx(node.lineno, node.col_offset)
                    end = byte_idx(node.end_lineno, node.end_col_offset)
                    dots = '.' * new_level
                    edits.append((start, end, f"from {dots}{new_mod} import {', '.join(new_aliases)}".encode('utf-8')))
            else:
                mod = node.module or ''
                mapped = prefix_map.get(mod)
                if mapped is None and mod.startswith('ep_loop'):
                    raise ValueError(f'Unmapped import-from {mod} in {src_rel_path}')
                if mapped is not None:
                    new_aliases = []
                    for alias in node.names:
                        cand = f'{mod}.{alias.name}'
                        if cand in DOTTED_MODULE_MAP:
                            leaf = DOTTED_MODULE_MAP[cand].split('.')[-1]
                            new_aliases.append(f'{leaf} as {alias.asname}' if alias.asname else leaf)
                        else:
                            new_aliases.append(f'{alias.name} as {alias.asname}' if alias.asname else alias.name)
                    start = byte_idx(node.lineno, node.col_offset)
                    end = byte_idx(node.end_lineno, node.end_col_offset)
                    edits.append((start, end, f"from {mapped} import {', '.join(new_aliases)}".encode('utf-8')))

    edits.sort(key=lambda item: item[0], reverse=True)
    result = raw
    for start, end, repl in edits:
        result = result[:start] + repl + result[end:]
    text = result.decode('utf-8')
    ast.parse(text, filename=dst_rel_path)
    return text


def patch_checkpoint_and_output_paths(source, src_rel_path):
    """Apply exact, minimal structural patches for runner paths & output names."""
    # 1. Shared model root in train_stage_distillation.py
    if src_rel_path == 'scripts/train_stage_distillation.py':
        guard = '            if not resolved.is_relative_to(root):\n'
        if source.count(guard) != 1 or source.count('import json\n') != 1:
            raise ValueError('Review runner model path guard against train_stage_distillation.py')
        source = source.replace('import json\n', 'import json\nimport os\n', 1)
        source = source.replace(guard, (
            '            shared_root = (os.environ.get("RT_MODEL_ROOT") or os.environ.get("RUNNER_MODEL_ROOT")) '
            'if name == "Model" else None\n'
            '            shared_model = (shared_root and Path(os.path.abspath(path)).is_relative_to(root / "models")\n'
            '                            and resolved.is_relative_to(Path(shared_root).resolve()))\n'
            '            if not (resolved.is_relative_to(root) or shared_model):\n'
        ), 1)

    # 2. Allow symlinked/env-overridden RLT release in rlt_actor.py
    if src_rel_path == 'ep_loop/fastpath/rlt_actor.py':
        source = source.replace('import json\n', 'import json\nimport os\n', 1)
        old_rel = "RELEASE = Path(__file__).resolve().parents[2] / 'audit/vllm_rlt_v020_release_20261120_144351'"
        new_rel = "RELEASE = Path(os.environ.get('RT_RLT_RELEASE') or (Path(__file__).resolve().parents[2] / 'runtime_envs/rlt_release'))"
        if old_rel not in source:
            raise ValueError('Expected RELEASE line in rlt_actor.py')
        source = source.replace(old_rel, new_rel, 1)
        source = source.replace("'external/vllm-rlt'", "'runtime_envs/rlt_src'", 1)
        source = source.replace('InferMatrixLab/vllm-rlt', 'dyn-engine', 1)
        source = source.replace('is_relative_to(checkout):', 'is_relative_to(checkout.resolve()):', 1)
        source = source.replace("'ep_loop.fastpath.rlt_server'", "'rtcore.engine.dyn_srv'", 1)

    # 3. Allow loading both old (ep_loop_student_policy) and new (rt_student_policy) checkpoints in rlt_server.py
    if src_rel_path == 'ep_loop/fastpath/rlt_server.py':
        old_pop = (
            "if values.get('model_type') == 'ouro' and values.get('ep_loop_student_policy') == 'ragged':\n"
            "                values.pop('ep_loop_student_policy')"
        )
        new_pop = (
            "if values.get('model_type') == 'ouro':\n"
            "                for _k in [k for k in values if k.endswith('_student_policy') and values[k] == 'ragged']:\n"
            "                    values.pop(_k)"
        )
        if old_pop not in source:
            raise ValueError('Expected student_policy pop block in rlt_server.py')
        source = source.replace(old_pop, new_pop, 1)

    # 4. Dynamic vLLM registration & worker extension paths in vllm_server.py / actor.py
    if src_rel_path == 'ep_loop/fastpath/vllm_server.py':
        source = source.replace("model_module = 'vllm_ouro_v026' if modern else 'vllm_ouro'",
                                "model_module = 'serve_arch_v2' if modern else 'serve_arch_v1'", 1)
        source = source.replace("f'ep_loop.fastpath.{model_module}:OuroForCausalLM'",
                                "f'rtcore.engine.{model_module}:OuroForCausalLM'", 1)
        source = source.replace("'ep_loop.fastpath.vllm_worker.OuroWorkerExtension'",
                                "'rtcore.engine.serve_ext.ServeWorkerExt'", 1)
    if src_rel_path == 'ep_loop/fastpath/actor.py':
        source = source.replace("'ep_loop.fastpath.vllm_server'", "'rtcore.engine.serve_srv'", 1)

    # 5. Resume compatibility: ignore non-functional metadata ('paper', 'run_name') in checkpointing.py
    if src_rel_path == 'ep_loop/checkpointing.py':
        anchor = "        for key in ('save_every_updates',"
        if anchor not in source:
            raise ValueError('Expected metadata strip block in checkpointing.py')
        source = source.replace(
            anchor,
            "        config.pop('paper', None)\n        config.pop('run_name', None)\n" + anchor,
            1,
        )

    # 6. Checkpoints dir & step_XXXXXX naming across checkpointing/training/eval files
    if src_rel_path in {
        'ep_loop/fastpath/verl_training.py',
        'ep_loop/fastpath/ra_training.py',
        'ep_loop/fastpath/rltt_training.py',
        'ep_loop/fastpath/checkpoints.py',
        'ep_loop/fastpath/evaluation.py',
    }:
        source = source.replace("'checkpoints'", "'ckpts'")
        source = source.replace('"checkpoints"', '"ckpts"')
        source = source.replace("f'update_{update:06d}'", "f'step_{update:06d}'")
        source = source.replace("f'update_{completed:06d}'", "f'step_{completed:06d}'")
        source = source.replace("f'.update_{completed:06d}.pending'", "f'.step_{completed:06d}.pending'")
        source = source.replace("'update_*'", "'step_*'")
        source = source.replace("'update_'", "'step_'")
        source = source.replace("'evaluation'", "'eval_out'")

    # 7. Method tags in summary.json for m3/m4
    if src_rel_path == 'ep_loop/fastpath/ra_training.py':
        source = source.replace("method='RA'", "method='m3'")
        source = source.replace('RA ', 'm3 ')
        source = source.replace(' RA', ' m3')
    if src_rel_path == 'ep_loop/fastpath/rltt_training.py':
        source = source.replace("method='RLTT'", "method='m4'")
    if src_rel_path == 'ep_loop/ragged_aware.py':
        source = source.replace('RA ', 'm3 ')
        source = source.replace(' RA', ' m3')

    # 8b. Execution mode string values in execution.py
    if src_rel_path == 'ep_loop/execution.py':
        for old_m, new_m in EXEC_MODE_MAP.items():
            source = source.replace(f"'{old_m}'", f"'{new_m}'")
            source = source.replace(f'execution_mode={old_m}', f'execution_mode={new_m}')

    # 8. Evaluation group labels & bench modes
    if src_rel_path == 'ep_loop/evaluation_data.py':
        source = source.replace("f'Static {loops}-Loop'", "f'grp_s{loops}'")
    if src_rel_path == 'scripts/evaluate_benchmark_suite.py':
        source = source.replace('MODES = {"static2": 2, "ragged": 4, "dense4": 4}',
                                'MODES = {"p1": 2, "p2": 4, "p3": 4}', 1)
        source = source.replace('if mode == "ragged":', 'if mode == "p2":', 1)
        source = source.replace('args.modes != ["ragged"]', 'args.modes != ["p2"]')
        source = source.replace('if any(mode != "ragged" for mode in args.modes)',
                                'if any(mode != "p2" for mode in args.modes)', 1)
        source = source.replace('ragged = mode == "ragged"', 'ragged = mode == "p2"', 1)
        source = source.replace('"--ragged-threshold"', '"--dyn-threshold"', 1)
        source = source.replace('args.ragged_threshold', 'args.dyn_threshold')
        source = source.replace('Ragged worker', 'Dyn worker')
        source = source.replace('Ragged workers', 'Dyn workers')
        source = source.replace('ROOT / "ep_loop_envs/vllm026/bin/vllm"',
                                'Path(os.environ.get("RT_VLLM_ENV") or (ROOT / "runtime_envs/vllm026")) / "bin/vllm"', 1)

    if src_rel_path == 'scripts/evaluate_stage_distillation.py':
        source = source.replace("ROOT / 'ep_loop_envs/vllm026/bin/python'",
                                "Path(os.environ.get('RT_VLLM_ENV') or (ROOT / 'runtime_envs/vllm026')) / 'bin/python'", 1)
        source = source.replace("'scripts/evaluate_fastpath.py'", "'scripts/run_eval_fast.py'")
    if src_rel_path == 'scripts/evaluate_fastpath.py':
        source = source.replace("'evaluate_stage_distillation.py'", "'run_eval.py'")
    if src_rel_path == 'ep_loop/fastpath/evaluation.py':
        source = source.replace("'scripts/evaluate_fastpath.py'", "'scripts/run_eval_fast.py'")
    if src_rel_path == 'scripts/screen_rad_opd_candidates.py':
        source = source.replace("'train':", "'pool_full':", 1)
        source = source.replace("'short_train':", "'pool_4k':", 1)
        source = source.replace("'short_train_8k':", "'pool_8k':", 1)
    if src_rel_path == 'ep_loop/reproducibility.py':
        source = source.replace('"ep_loop/*.py"', '"rtcore/*.py"', 1)
    if src_rel_path == 'ep_loop/ouro.py':
        source = source.replace('"RAD rollout requires internal caching and unpadded positions"',
                                '"Dynamic rollout requires internal caching and unpadded positions"', 1)
    if src_rel_path == 'ep_loop/config.py':
        source = source.replace(
            'note="Metadata/count checks do not independently establish the original paper dataset identity"',
            'note="Metadata/count checks do not verify dataset content identity"',
            1,
        )

    return source


def translate_shell_script(source, src_rel_path):
    """Strip comments and translate shell entry points."""
    out_lines = []
    for idx, line in enumerate(source.splitlines()):
        stripped = line.lstrip()
        if idx == 0 and stripped.startswith('#!'):
            out_lines.append(line)
            continue
        if stripped.startswith('#'):
            continue
        out_lines.append(line)
    text = '\n'.join(out_lines) + '\n'

    if src_rel_path == 'scripts/install_vllm026.sh':
        text = text.replace('ep_loop_envs/vllm026', 'runtime_envs/vllm026')
        return text

    if src_rel_path == 'scripts/baselines.sh':
        # Rewrite inline Python imports first
        for src_mod, dst_mod in sorted(DOTTED_MODULE_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
            text = re.sub(rf'(?<![A-Za-z0-9_]){re.escape(src_mod)}(?![A-Za-z0-9_])', dst_mod, text)

        # Rewrite script names & paths
        for src_p, dst_p in sorted(SCRIPT_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
            text = text.replace(src_p, dst_p)
        for src_p, dst_p in sorted(OUTPUT_PATH_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
            text = text.replace(src_p, dst_p)

        # CLI method names in baselines.sh
        replacements = [
            ('[LoopOPD]', '[m2]'),
            ('[RAD-OPD]', '[m1]'),
            ('[RA]', '[m3]'),
            ('[RLTT]', '[m4]'),
            ('LoopOPD|RAD-OPD|RA|RLTT', 'm1|m2|m3|m4'),
            ('[LoopOPD] [RAD-OPD] [RA] [RLTT]', '[m1] [m2] [m3] [m4]'),
            ('methods=(RAD-OPD)', 'methods=(m1)'),
            ('methods=(LoopOPD)', 'methods=(m2)'),
            ('*" LoopOPD "*', '*" m2 "*'),
            ('*" RAD-OPD "*', '*" m1 "*'),
            ('[[ $method == LoopOPD ]]', '[[ $method == m2 ]]'),
            ('[[ $method == RAD-OPD ]]', '[[ $method == m1 ]]'),
            ('[[ $method == RA ]]', '[[ $method == m3 ]]'),
            ('[[ $method == RLTT ]]', '[[ $method == m4 ]]'),
            ("if method == 'RA':", "if method == 'm3':"),
            ("elif method == 'RLTT':", "elif method == 'm4':"),
            ("update_dir=$(printf 'update_%06d' \"$updates\")", "update_dir=$(printf 'step_%06d' \"$updates\")"),
            ('checkpoint_dir="$output/checkpoints/$update_dir"', 'checkpoint_dir="$output/ckpts/$update_dir"'),
            ('eval_output="$output/evaluation/$eval_suite/pred.jsonl"', 'eval_output="$output/eval_out/$eval_suite/pred.jsonl"'),
            ('--output "$output/screening"', '--output "$output/filter_out"'),
            # Neutralize Chinese messages
            ("printf '用法  bash scripts/run_jobs.sh [m2] [m1] [m3] [m4] [--screen] [--quick] [--dry-run]\\n' >&2",
             "printf 'Usage: bash scripts/run_jobs.sh [m1] [m2] [m3] [m4] [--screen] [--quick] [--dry-run]\\n' >&2"),
            ("'--screen 仅用于 LoopOPD'", "'--screen only applies to m2'"),
            ("'--quick 仅用于 RAD-OPD'", "'--quick only applies to m1'"),
            ("'实验输出目录必须位于 %s 内：%s\\n'", "'Output directory must stay inside %s: %s\\n'"),
            ("'筛选候选必须是 DAPO JSONL'", "'Filter candidates must be JSONL'"),
            ("'找不到 verl，请使用项目的 .venv'", "'verl not found; use project .venv'"),
            ('f"找不到可执行的 vLLM Python {implementation[\'vllm_python_bin\']}"',
             'f"Missing executable serve Python {implementation[\'vllm_python_bin\']}"'),
            ("'MATH-500 判分需要 requirements-core.txt 中的 math-verify'",
             "'math-verify from requirements-core.txt is required'"),
            ("f'训练尚未完整保存到第 {updates} 步'", "f'Incomplete checkpoint at step {updates}'"),
            ("f'最终权重文件不完整 {checkpoint}'", "f'Incomplete final weights at {checkpoint}'"),
        ]
        for old, new in replacements:
            text = text.replace(old, new)

        # Apply remaining symbol map (env vars, etc.)
        text = build_word_translator(SYMBOL_MAP)(text)
    return text


def translate_python_file(source, src_rel_path):
    """Full privacy pipeline for a Python file in the runner snapshot."""
    # 1. Strip comments and docstrings first (eliminates paper refs / prose).
    text = strip_python_comments_and_docstrings(source, filename=src_rel_path)
    # 2. Rewrite imports cleanly via AST.
    text = rewrite_python_imports(text, src_rel_path)
    # 3. Targeted structural patches (shared model root, checkpoint/output paths).
    text = patch_checkpoint_and_output_paths(text, src_rel_path)
    # 4. Replace output/config paths inside strings.
    for src_p, dst_p in sorted(OUTPUT_PATH_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
        text = text.replace(src_p, dst_p)
    # 5. Replace exact symbols, identifiers, env vars, RPCs, labels.
    text = build_word_translator(SYMBOL_MAP)(text)
    # 6. Sanitize any remaining research prose in error/help strings (safe words only).
    text = text.replace('DAPO ', 'pool ').replace(' DAPO', ' pool')
    text = re.sub(r'(?<![A-Za-z0-9_])OPD(?![A-Za-z0-9_])', 'trainer', text)
    # Validate syntax of transformed file.
    ast.parse(text, filename=FILE_MAP[src_rel_path])
    return text


def audit_tree(destination):
    """Scan all files and paths in destination for forbidden private terms."""
    findings = []
    for path in sorted(destination.rglob('*')):
        rel = path.relative_to(destination).as_posix()
        rel_bytes = rel.encode('utf-8')
        if PRIVATE_CONTENT.search(rel_bytes) or PRIVATE_CONTENT_CI.search(rel_bytes):
            findings.append(f'PATH: {rel}')
        if path.is_symlink():
            findings.append(f'SYMLINK: {rel}')
        elif path.is_file():
            data = path.read_bytes()
            for pat in (PRIVATE_CONTENT, PRIVATE_CONTENT_CI):
                for match in pat.finditer(data):
                    line_no = data.count(b'\n', 0, match.start()) + 1
                    findings.append(f'CONTENT: {rel}:{line_no}: {match.group(0).decode("utf-8", "replace")!r}')
                    break
    return findings


def verify_snapshot_runtime(destination):
    """Syntax-check all scripts and verify all runner Python modules compile & import-resolve."""
    for sh_file in sorted(destination.glob('scripts/*.sh')):
        subprocess.run(['bash', '-n', str(sh_file)], check=True)
    for py_file in sorted(destination.rglob('*.py')):
        ast.parse(py_file.read_text(encoding='utf-8'), filename=str(py_file.relative_to(destination)))
    # Check that every internal `rtcore.*` or `scripts.*` import points to an existing file in snapshot!
    present = {p.relative_to(destination).as_posix() for p in destination.rglob('*.py')}
    missing_imports = []
    for py_file in sorted(destination.rglob('*.py')):
        rel = py_file.relative_to(destination)
        tree = ast.parse(py_file.read_text(encoding='utf-8'), filename=str(rel))
        pkg_parts = list(rel.parts[:-1])
        for node in ast.walk(tree):
            candidates = []
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == PUBLIC_PACKAGE or alias.name.startswith((f'{PUBLIC_PACKAGE}.', 'scripts.')):
                        candidates.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = pkg_parts[:len(pkg_parts) - node.level + 1]
                    mod = '.'.join(base + (node.module.split('.') if node.module else []))
                    if mod.startswith((PUBLIC_PACKAGE, 'scripts')):
                        candidates.append(mod)
                elif node.module and (node.module == PUBLIC_PACKAGE or node.module.startswith((f'{PUBLIC_PACKAGE}.', 'scripts.'))):
                    candidates.append(node.module)
            for mod in candidates:
                as_file = mod.replace('.', '/') + '.py'
                as_pkg = mod.replace('.', '/') + '/__init__.py'
                if as_file not in present and as_pkg not in present:
                    missing_imports.append(f'{rel}: unresolved import {mod}')
    if missing_imports:
        raise ValueError('Broken internal imports in snapshot:\n' + '\n'.join(missing_imports))


def export(commit, destination, *, verify=True):
    validate_mappings()
    if not destination.is_dir() or any(destination.iterdir()):
        raise ValueError('Snapshot destination must be an empty directory')

    tracked = {}
    for entry in subprocess.check_output(['git', 'ls-tree', '-rz', commit]).split(b'\0'):
        if not entry:
            continue
        metadata, filename = entry.split(b'\t', 1)
        name = filename.decode('utf-8')
        if name in FILE_MAP:
            if metadata.split()[0] not in {b'100644', b'100755'}:
                raise ValueError(f'Snapshot requires a regular file: {name}')
            tracked[name] = metadata.split()[0] == b'100755'

    missing = sorted(set(FILE_MAP) - set(tracked))
    if missing:
        raise ValueError(f'Missing runtime files in commit {commit}: {missing}')

    with TemporaryDirectory(prefix='runner-extract-') as raw_dir:
        raw_root = Path(raw_dir)
        archive = subprocess.check_output(['git', 'archive', commit, '--', *sorted(FILE_MAP)])
        subprocess.run(['tar', '-xf', '-', '-C', str(raw_root)], input=archive, check=True)

        for src_name, dst_name in sorted(FILE_MAP.items()):
            src_path = raw_root / src_name
            dst_path = destination / dst_name
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if src_name in ASSET_MAP:
                if src_name.startswith('requirements-') and src_name.endswith('.txt'):
                    lines = [ln for ln in src_path.read_text(encoding='utf-8').splitlines()
                             if not ln.lstrip().startswith('#')]
                    dst_path.write_text('\n'.join(lines).strip() + '\n', encoding='utf-8')
                else:
                    shutil.copyfile(src_path, dst_path)
            elif src_name.endswith('.py'):
                text = src_path.read_text(encoding='utf-8')
                translated = translate_python_file(text, src_name)
                dst_path.write_text(translated, encoding='utf-8')
            elif src_name.endswith('.sh'):
                text = src_path.read_text(encoding='utf-8')
                translated = translate_shell_script(text, src_name)
                dst_path.write_text(translated, encoding='utf-8')
            else:
                shutil.copyfile(src_path, dst_path)
            if tracked[src_name]:
                dst_path.chmod(0o755)

    (destination / '.gitignore').write_text(RUNNER_IGNORE, encoding='utf-8')

    expected = set(FILE_MAP.values()) | {'.gitignore'}
    exported = {p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()}
    if exported != expected:
        raise ValueError(f'Snapshot files mismatch: extra={exported - expected}, missing={expected - exported}')

    findings = audit_tree(destination)
    if findings:
        raise ValueError('Privacy audit failed:\n' + '\n'.join(findings))

    if verify:
        verify_snapshot_runtime(destination)

    return sorted(exported)


_TRANSIENT_GIT_ERROR = re.compile(
    r'gnutls_handshake\(\) failed: The TLS connection was non-properly terminated'
    r'|gnutls recv error \(-110\)|SSL_ERROR_SYSCALL|connection (?:reset|timed out)'
    r'|operation timed out|could not resolve host|failed to connect to'
    r'|(?:returned error:|HTTP) (?:502|503|504)\b|curl (?:18|28|52|56|92)\b',
    re.IGNORECASE,
)


def _remote_git(cwd, operation, *args):
    """Retry transient transport failures without replaying local commits."""
    for attempt in range(4):
        command = ['git', operation, *args]
        checkout = None
        if operation == 'clone':
            # A failed transfer can leave an incomplete checkout behind.
            checkout = cwd / f'checkout-{attempt}'
            command.append(str(checkout))
        result = subprocess.run(command, cwd=cwd, env={**os.environ, 'LC_ALL': 'C'},
                                stderr=subprocess.PIPE, text=True, errors='replace')
        if result.stderr:
            print(result.stderr, file=sys.stderr, end='', flush=True)
        if result.returncode == 0:
            return checkout
        if attempt == 3 or result.returncode < 0 or not _TRANSIENT_GIT_ERROR.search(result.stderr):
            raise SystemExit(result.returncode)
        delay = 2 ** attempt
        print(f'Retrying git {operation} in {delay}s (attempt {attempt + 2}/4)',
              file=sys.stderr, flush=True)
        time.sleep(delay)


def publish(commit, *, push_main=False):
    if push_main:
        urls = subprocess.check_output(
            ['git', 'remote', 'get-url', '--push', '--all', 'origin'], text=True).splitlines()
        if len(urls) != 1 or urls[0].removesuffix('.git') not in (
                f'https://github.com/{RESEARCH_REPO}', f'git@github.com:{RESEARCH_REPO}'):
            raise SystemExit(f'Expected a single origin push URL for {RESEARCH_REPO}')

    with TemporaryDirectory(prefix='runner-publish-') as temporary:
        work = Path(temporary)
        snapshot = work / 'snapshot'
        snapshot.mkdir()
        exported = export(commit, snapshot, verify=True)
        print(f'Runner snapshot verified: {len(exported)} files', flush=True)
        checkout = _remote_git(work, 'clone', '-q', '--depth', '1', '--no-tags',
                               '--branch', 'main', RUNNER_REMOTE)

        def git(*args, **options):
            return subprocess.run(['git', '-C', str(checkout), *args], **options)

        git('rm', '-r', '--quiet', '--', '.', check=True)
        shutil.copytree(snapshot, checkout, dirs_exist_ok=True)
        git('add', '--all', '--', '.', check=True)
        difference = git('diff', '--cached', '--quiet')
        if difference.returncode == 1:
            git('diff', '--cached', '--check', check=True)
            git('-c', 'user.name=Runner Sync', '-c', 'user.email=runner-sync@users.noreply.github.com',
                'commit', '-qm', 'Publish minimal runtime snapshot', check=True)
        else:
            difference.check_returncode()

        # Prepare both sides before the first push. A rerun after a partial
        # publish can safely push the same research commit again.
        if push_main:
            _remote_git(Path.cwd(), 'push', 'origin', f'{commit}:refs/heads/main')
        if difference.returncode == 0:
            print('Runner snapshot is already current.')
        else:
            _remote_git(checkout, 'push', 'origin', 'HEAD:refs/heads/main')
        git('rev-parse', 'HEAD', check=True)


def build_text_mapping(*, reverse=False):
    """Build combined mapping for translating commands, logs, and tracebacks."""
    combined = {}
    # Order matters only for unique keys; longest keys win in regex.
    combined.update(FILE_MAP)
    combined.update(DOTTED_MODULE_MAP)
    combined.update(OUTPUT_PATH_MAP)
    combined.update(SYMBOL_MAP)
    combined.update(EXEC_MODE_MAP)
    combined['ep_loop'] = 'rtcore'
    combined['ep_loop_runs'] = 'runs'
    if not reverse:
        return combined
    rev = {}
    for src, dst in combined.items():
        rev.setdefault(dst, src)
    rev.update({v: k for k, v in BENCH_MODE_MAP.items()})
    rev['ckpts'] = 'checkpoints'
    rev['eval_out'] = 'evaluation'
    rev['filter_out'] = 'screening'
    return rev


def translate_text(text, *, reverse=False):
    mapping = build_text_mapping(reverse=reverse)
    # Replace path/file entries via exact substring (longest first), then word-boundary symbols.
    path_keys = [k for k in mapping if '/' in k or '.' in k]
    word_keys = {k: v for k, v in mapping.items() if k not in path_keys}
    for k in sorted(path_keys, key=len, reverse=True):
        text = text.replace(k, mapping[k])
    if word_keys:
        text = build_word_translator(word_keys)(text)
    if reverse:
        text = re.sub(r'\bstep_(\d{6})\b', r'update_\1', text)
        text = re.sub(r'\bgrp_s(\d+)\b', r'Static \1-Loop', text)
    else:
        text = re.sub(r'\bupdate_(\d{6})\b', r'step_\1', text)
    return text


def sanitize_config_dict(config, *, run_name='exp_run'):
    """Produce a remote-safe config JSON keeping all functional keys intact."""
    cleaned = json.loads(json.dumps(config))
    cleaned.pop('paper', None)
    cleaned['run_name'] = run_name
    data = cleaned.get('data', {})
    if isinstance(data.get('train_path'), str):
        tp = data['train_path']
        for src, dst in sorted(OUTPUT_PATH_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
            tp = tp.replace(src, dst)
        data['train_path'] = tp
    ev = cleaned.get('evaluation', {})
    if isinstance(ev.get('data_path'), str):
        dp = ev['data_path']
        for src, dst in sorted(OUTPUT_PATH_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
            dp = dp.replace(src, dst)
        ev['data_path'] = dp
    impl = cleaned.get('implementation', {})
    if isinstance(impl.get('vllm_python_bin'), str):
        impl['vllm_python_bin'] = impl['vllm_python_bin'].replace('ep_loop_envs/vllm026', 'runtime_envs/vllm026')
    if impl.get('execution_mode') in EXEC_MODE_MAP:
        impl['execution_mode'] = EXEC_MODE_MAP[impl['execution_mode']]
    return cleaned


def _canonical_hash(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def migrate_legacy_run_dir(run_dir, *, run_name='exp_run'):
    """In-place migrate a legacy run output dir (containing checkpoints/update_*) to runner filenames.

    Renames checkpoint directories, marker/config/state files, and log files to the
    anonymized runner convention and updates config_hash after sanitizing ckpt_cfg.json
    so `--resume` continues seamlessly with identical optimizer and RNG state.
    """
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)

    file_renames = [
        ('launch_config.json', 'cfg_in.json'),
        ('resolved_config.json', 'cfg_resolved.json'),
        ('screen_config.json', 'cfg_filter.json'),
        ('data_report.json', 'data_meta.json'),
        ('metrics.jsonl', 'step_log.jsonl'),
        ('summary.json', 'run_summary.json'),
        ('rollouts_rank0.jsonl', 'samples_r0.jsonl'),
        ('events_rank0.jsonl', 'trace_r0.jsonl'),
        ('events_rank0.timeline.log', 'trace_r0.timeline.log'),
        ('console_rank0.log', 'stdout_r0.log'),
        ('rlt_rollout.log', 'dyn_gen.log'),
    ]
    for old_name, new_name in file_renames:
        src = run_dir / old_name
        dst = run_dir / new_name
        if src.exists() and not dst.exists():
            src.rename(dst)

    for cfg_name in ('cfg_in.json', 'cfg_resolved.json'):
        cfg_path = run_dir / cfg_name
        if cfg_path.is_file():
            cleaned = sanitize_config_dict(json.loads(cfg_path.read_text(encoding='utf-8')), run_name=run_name)
            cfg_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    old_ckpts = run_dir / 'checkpoints'
    ckpts = run_dir / 'ckpts'
    if old_ckpts.is_dir() and not ckpts.exists():
        old_ckpts.rename(ckpts)

    if ckpts.is_dir():
        for entry in sorted(ckpts.iterdir()):
            if entry.is_symlink() and entry.name == 'latest':
                target = os.readlink(entry)
                if re.fullmatch(r'update_\d{6}', target):
                    new_target = 'step_' + target[7:]
                    tmp_link = ckpts / '.latest.migrate.tmp'
                    tmp_link.unlink(missing_ok=True)
                    tmp_link.symlink_to(new_target, target_is_directory=True)
                    tmp_link.replace(entry)
                continue
            if entry.is_dir() and re.fullmatch(r'update_\d{6}', entry.name):
                new_dir = ckpts / ('step_' + entry.name[7:])
                if not new_dir.exists():
                    entry.rename(new_dir)
                entry = new_dir
            if entry.is_dir() and re.fullmatch(r'step_\d{6}', entry.name):
                for old_n, new_n in (
                    ('checkpoint.complete.json', 'ckpt.done.json'),
                    ('run_config.json', 'ckpt_cfg.json'),
                    ('sampling_state.pt', 'rng_state.pt'),
                    ('training_state.pt', 'opt_state.pt'),
                ):
                    s = entry / old_n
                    d = entry / new_n
                    if s.is_file() and not d.exists():
                        s.rename(d)
                ckpt_cfg = entry / 'ckpt_cfg.json'
                done_path = entry / 'ckpt.done.json'
                if ckpt_cfg.is_file():
                    cleaned = sanitize_config_dict(
                        json.loads(ckpt_cfg.read_text(encoding='utf-8')), run_name=run_name
                    )
                    ckpt_cfg.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                    if done_path.is_file():
                        marker = json.loads(done_path.read_text(encoding='utf-8'))
                        marker['config_hash'] = _canonical_hash(cleaned)
                        done_path.write_text(json.dumps(marker, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                hf_cfg = entry / 'huggingface' / 'config.json'
                if hf_cfg.is_file():
                    cfg_obj = json.loads(hf_cfg.read_text(encoding='utf-8'))
                    if 'ep_loop_student_policy' in cfg_obj:
                        cfg_obj['rt_student_policy'] = cfg_obj.pop('ep_loop_student_policy')
                        hf_cfg.write_text(json.dumps(cfg_obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return run_dir


def _rename_component(name, *, reverse):
    """Map a single file or directory basename between main and runner conventions."""
    exact_fwd = {
        'checkpoints': 'ckpts',
        'evaluation': 'eval_out',
        'screening': 'filter_out',
        'RAD-OPD': 'm1',
        'LoopOPD': 'm2',
        'RA': 'm3',
        'RLTT': 'm4',
        **{k: v for k, v in OUTPUT_PATH_MAP.items() if '/' not in k and not k.startswith('.')},
        **BENCH_MODE_MAP,
    }
    if reverse:
        exact = {v: k for k, v in exact_fwd.items()}
        if name in exact:
            return exact[name]
        if re.fullmatch(r'step_\d{6}', name):
            return 'update_' + name[5:]
        for src, dst in sorted(OUTPUT_PATH_MAP.items(), key=lambda kv: len(kv[1]), reverse=True):
            if src.startswith('.') and name.endswith(dst):
                return name[:-len(dst)] + src
        return name
    else:
        if name in exact_fwd:
            return exact_fwd[name]
        if re.fullmatch(r'update_\d{6}', name):
            return 'step_' + name[7:]
        for src, dst in sorted(OUTPUT_PATH_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
            if src.startswith('.') and name.endswith(src):
                return name[:-len(src)] + dst
        return name


def restore_run_dir(src_dir, dst_dir, *, symlink_large=True):
    """Convert a downloaded remote runner output directory into readable main-repo layout."""
    src_dir = Path(src_dir).resolve()
    dst_dir = Path(dst_dir).resolve()
    if dst_dir.exists() and any(dst_dir.iterdir()):
        raise ValueError(f'Destination must be empty or nonexistent: {dst_dir}')
    dst_dir.mkdir(parents=True, exist_ok=True)
    text_exts = {'.log', '.txt', '.json', '.jsonl'}
    large_exts = {'.pt', '.pth', '.safetensors', '.bin', '.ckpt'}

    count = 0
    for item in sorted(src_dir.rglob('*')):
        rel_parts = [_rename_component(p, reverse=True) for p in item.relative_to(src_dir).parts]
        target = dst_dir.joinpath(*rel_parts)
        if item.is_symlink():
            link_target = os.readlink(item)
            mapped_link = _rename_component(link_target, reverse=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(mapped_link)
            continue
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if symlink_large and (item.suffix in large_exts or item.stat().st_size > 20 * 1024 * 1024):
            target.symlink_to(item)
        elif item.suffix in text_exts:
            text = item.read_text(encoding='utf-8', errors='replace')
            target.write_text(translate_text(text, reverse=True), encoding='utf-8')
        else:
            shutil.copy2(item, target)
        count += 1
    return count


def dump_mapping_json():
    return {
        'package': {MAIN_PACKAGE: PUBLIC_PACKAGE},
        'modules': MODULE_MAP,
        'scripts': SCRIPT_MAP,
        'assets': ASSET_MAP,
        'symbols': SYMBOL_MAP,
        'outputs_and_paths': OUTPUT_PATH_MAP,
        'checkpoint_tokens': DIR_TOKEN_MAP,
        'bench_modes': BENCH_MODE_MAP,
        'cli_methods': CLI_METHOD_MAP,
        'execution_modes': EXEC_MODE_MAP,
    }


def main():
    validate_mappings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path.cwd(), help='Main research repository root')
    actions = parser.add_subparsers(dest='action', required=True)

    p_export = actions.add_parser('export', help='Build and verify a minimal anonymized runner snapshot')
    p_export.add_argument('commit', nargs='?', default='HEAD')
    p_export.add_argument('destination', type=Path)
    p_export.add_argument('--list', action='store_true')
    p_export.add_argument('--no-verify', action='store_true')

    p_audit = actions.add_parser('audit', help='Audit a snapshot directory or commit for private leaks')
    p_audit.add_argument('target', help='Directory path or git commit ref (default HEAD)', nargs='?', default='HEAD')

    p_pub = actions.add_parser('publish', help='Export, verify, and push to the runner GitHub repository')
    p_pub.add_argument('commit', nargs='?', default='HEAD')
    p_pub.add_argument('--push-main', action='store_true',
                       help='Also push the verified source commit to origin/main before the runner')

    p_names = actions.add_parser('names', help='Print source-to-runner mapping tables')
    p_names.add_argument('--json', action='store_true')

    p_tr = actions.add_parser('translate', help='Translate commands, logs, or tracebacks on stdin')
    p_tr.add_argument('--reverse', action='store_true', help='Runner -> main repo (for reading remote logs/errors)')

    p_cfg = actions.add_parser('sanitize-config', help='Strip paper metadata and translate paths in a config JSON')
    p_cfg.add_argument('input', type=Path)
    p_cfg.add_argument('output', type=Path, nargs='?')
    p_cfg.add_argument('--run-name', default='exp_run')

    p_restore = actions.add_parser('restore-run', help='Convert a downloaded remote run dir to readable main-repo names')
    p_restore.add_argument('src', type=Path)
    p_restore.add_argument('dst', type=Path)
    p_restore.add_argument('--copy-large', action='store_true', help='Copy large weights instead of symlinking')

    p_mig = actions.add_parser('migrate-run', help='In-place migrate a legacy run output dir to anonymized runner filenames')
    p_mig.add_argument('run_dir', type=Path)
    p_mig.add_argument('--run-name', default='exp_run')

    args = parser.parse_args()

    if args.action == 'export':
        dest = args.destination.resolve()
        os.chdir(args.source)
        files = export(args.commit, dest, verify=not args.no_verify)
        print(f'Runner snapshot: {len(files)} files')
        if args.list:
            print(*files, sep='\n')
    elif args.action == 'audit':
        target_path = Path(args.target)
        if target_path.is_dir():
            findings = audit_tree(target_path.resolve())
            verify_snapshot_runtime(target_path.resolve())
        else:
            os.chdir(args.source)
            with TemporaryDirectory(prefix='runner-audit-') as tmp:
                export(args.target, Path(tmp), verify=True)
                findings = audit_tree(Path(tmp))
        if findings:
            print('\n'.join(findings), file=sys.stderr)
            raise SystemExit(1)
        print('Privacy audit and runtime import checks PASSED.')
    elif args.action == 'publish':
        os.chdir(args.source)
        commit = subprocess.check_output(['git', 'rev-parse', '--verify', '--end-of-options',
                                          args.commit + '^{commit}'], text=True).strip()
        publish(commit, push_main=args.push_main)
    elif args.action == 'names':
        if args.json:
            print(json.dumps(dump_mapping_json(), ensure_ascii=False, indent=2))
        else:
            for section, table in dump_mapping_json().items():
                print(f'[{section}]')
                for k, v in table.items():
                    print(f'  {k}\t->\t{v}')
    elif args.action == 'translate':
        sys.stdout.write(translate_text(sys.stdin.read(), reverse=args.reverse))
    elif args.action == 'sanitize-config':
        raw = json.loads(args.input.read_text(encoding='utf-8'))
        # Resolve "extends" if present so remote config is self-contained!
        if 'extends' in raw:
            sys.path.insert(0, str(args.source.resolve()))
            from ep_loop.config import load_config
            raw = load_config(args.input)
        cleaned = sanitize_config_dict(raw, run_name=args.run_name)
        rendered = json.dumps(cleaned, ensure_ascii=False, indent=2) + '\n'
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding='utf-8')
        else:
            sys.stdout.write(rendered)
    elif args.action == 'restore-run':
        n = restore_run_dir(args.src, args.dst, symlink_large=not args.copy_large)
        print(f'Restored {n} files into {args.dst.resolve()}')
    elif args.action == 'migrate-run':
        out = migrate_legacy_run_dir(args.run_dir, run_name=args.run_name)
        print(f'Migrated {out} to anonymized runner layout')


if __name__ == '__main__':
    main()
