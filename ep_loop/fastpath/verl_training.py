"""Train Ouro LoopOPD and RAD-OPD with verl FSDP and external rollouts."""
import fcntl
from functools import partial
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import time
from types import MethodType

import numpy as np
from tensordict import TensorDict
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from verl.trainer.config import CheckpointConfig
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, kl_penalty
from verl.utils import tensordict_utils as tu
from verl.workers.config import DistillationLossConfig, FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

from ep_loop.checkpointing import copy_resume_metrics, validate_resume_config
from ep_loop.config import assets_status, student_budget, validate_training_config
from ep_loop.cpu_runtime import configure_cpu_threads
from ep_loop.data import canonical_hash, prepare_training_records, sample_rollout_indices
from ep_loop.observability import RunLogger, append_jsonl, write_json
from ep_loop.ouro import OuroBackend, load_ouro
from ep_loop.ragged import replay_trace, sample_training_threshold
from ep_loop.reproducibility import rank_seed, seed_everything

from .checkpoints import checkpoint_due
from .rlt_rollout import generate_rlt_rollouts
from .rollout import RolloutBatcher

ROOT = Path(__file__).resolve().parents[2]


def has_contiguous_repetition(token_ids):
    """Detect at least eight full repeats of a 1–64 token period spanning 128 tokens or more."""
    if len(token_ids) < 128:
        return False

    tokens = np.asarray(token_ids)
    for period in range(1, min(64, len(tokens) // 8) + 1):
        repeats = max(8, (128 + period - 1) // period)
        mismatches = np.flatnonzero(tokens[period:] != tokens[:-period])
        matching_runs = np.diff(mismatches, prepend=-1, append=len(tokens) - period) - 1
        if (matching_runs >= (repeats - 1) * period).any():
            return True
    return False


@torch.no_grad()
def build_batch(samples, teacher, loops, ragged):
    """Store one set of predictor positions and dense teacher states per response."""
    predictors, targets, depths = [], [], []
    for record, _, response in samples:
        prompt, tokens = record['input_ids'], response.token_ids
        if not prompt or not tokens:
            raise ValueError('OPD requires nonempty prompts and rollouts')
        ids = torch.tensor(prompt + tokens[:-1])
        trace = teacher.response_trace(ids[None].to(teacher.device), loops, len(prompt) - 1)
        predictors.append(ids)
        targets.append(trace.states[-1].cpu())
        if ragged:
            depths.append(torch.tensor(response.exit_depths))

    lengths = torch.tensor([len(states) for states in targets])
    batch = TensorDict({
        'input_ids': torch.nested.as_nested_tensor(predictors, layout=torch.jagged),
        'teacher_states': torch.nested.as_nested_tensor(targets, layout=torch.jagged),
        'loss_mask': torch.arange(lengths.max()) < lengths[:, None],
    }, batch_size=[len(samples)])
    if ragged:
        batch['exit_depths'] = torch.nested.as_nested_tensor(depths, layout=torch.jagged)
    tu.assign_non_tensor(batch, use_dynamic_bsz=False, micro_batch_size_per_gpu=1,
                         opd_response_count=len(samples))
    return batch


def readout_chunks(readout, student_states, teacher_states, chunk_size, checkpoint_readout):
    if checkpoint_readout:
        readout = partial(checkpoint, readout, use_reentrant=False)
    chunks = zip(student_states.split(chunk_size), teacher_states.split(chunk_size), strict=True)
    return [readout(predictors, targets) for predictors, targets in chunks]


def reverse_kl(student, teacher_head, student_states, teacher_states, chunk_size, checkpoint_readout):
    def token_kl(predictors, targets):
        log_p = student.head(predictors).log_softmax(-1)
        with torch.no_grad(), student.autocast():
            log_q = teacher_head(targets).float().log_softmax(-1)
        return (log_p.exp() * (log_p - log_q)).sum(-1)

    return torch.cat(readout_chunks(token_kl, student_states, teacher_states, chunk_size, checkpoint_readout))


def student_topk_reverse_kl(student, teacher_head, student_states, teacher_states, chunk_size,
                           checkpoint_readout, *, top_k, policy_config):
    """Rethinking OPD's only_stu/student_p gradient for one optimizer step per rollout batch."""
    def token_log_probs(predictors, targets):
        student_logits = student.head(predictors)
        values, ids = student_logits.topk(top_k, dim=-1)
        log_p = values - student_logits.logsumexp(-1, keepdim=True)
        with torch.no_grad(), student.autocast():
            teacher_logits = teacher_head(targets).float()
            log_q = teacher_logits.gather(-1, ids) - teacher_logits.logsumexp(-1, keepdim=True)
        return log_p, log_q

    pairs = readout_chunks(token_log_probs, student_states, teacher_states, chunk_size, checkpoint_readout)
    student_chunks, teacher_chunks = zip(*pairs, strict=True)
    log_p, log_q = torch.cat(student_chunks), torch.cat(teacher_chunks)
    # The rollout batch is updated once. The replay at its initial weights supplies the old policy.
    old_log_p = log_p.detach()
    advantages = -kl_penalty(old_log_p, log_q, 'k1') * old_log_p.softmax(-1)
    # Rows are response positions and columns are candidates. Sum candidates, then average positions.
    loss, _ = compute_policy_loss_vanilla(
        old_log_prob=old_log_p, log_prob=log_p, advantages=advantages,
        response_mask=torch.ones_like(log_p, dtype=torch.bool), loss_agg_mode='seq-mean-token-sum',
        config=policy_config,
    )
    return loss


def opd_forward(model, input_ids, teacher_states, exit_depths, readout, *, loops, precision, detach_reused):
    student = OuroBackend(model, precision)
    first = input_ids.shape[1] - len(teacher_states)
    if exit_depths is None:
        trace = student.response_trace(input_ids, loops, first)
    else:
        trace = replay_trace(student, input_ids, loops, first, exit_depths, detach_reused=detach_reused)
    return readout(student, trace.states[-1], teacher_states)


class OuroOPDEngine(FSDPEngine):
    """Use verl microbatching and updates with an Ouro-specific loss forward."""

    def __init__(self, *args, config):
        self.opd_config = config
        super().__init__(*args)

    def _build_module(self):
        model = super()._build_module()
        algorithm = self.opd_config['algorithm']
        model.model.early_exit_gate.requires_grad_(False)
        if algorithm['student_policy'] == 'ragged':
            model.config.ep_loop_student_policy = 'ragged'
        model.forward = MethodType(partial(
            opd_forward, loops=student_budget(self.opd_config),
            precision=self.opd_config['optimization']['mixed_precision'],
            detach_reused=algorithm.get('rad_detach_reused_kv', False),
        ), model)
        return model

    def forward_step(self, micro_batch, loss_function, forward_only):
        if len(micro_batch) != 1:
            raise ValueError('OPD trains one unpadded response per microbatch')
        batch = micro_batch.to(next(self.module.parameters()).device)
        depths = batch['exit_depths'].values() if 'exit_depths' in batch else None
        response_loss = self.module(
            batch['input_ids'].values()[None], batch['teacher_states'].values(), depths, loss_function,
        )
        # Each retained response contributes equally after averaging its tokens.
        loss = response_loss.mean() / tu.get(micro_batch, 'opd_response_count')
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite OPD loss')
        return loss, {'loss': loss.detach().item(), 'metrics': {}}


def save_update(engine, output, config, update, data_identity, data_rng, generator, export_model):
    folder = output / 'checkpoints' / f'update_{update:06d}'
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(exist_ok=True)
    contents = ['model', 'optimizer', 'extra']
    if export_model:
        contents.append('hf_model')
    engine.checkpoint_manager.checkpoint_save_contents = contents
    with TemporaryDirectory(prefix=f'.{folder.name}-', dir=folder.parent) as temporary:
        pending = Path(temporary) / 'checkpoint'
        engine.save_checkpoint(str(pending), global_step=update)
        torch.save(dict(data_rng=data_rng.getstate(), rollout_rng=generator.get_state()),
                   pending / 'sampling_state.pt')
        write_json(pending / 'run_config.json', config)
        write_json(pending / 'checkpoint.complete.json', dict(
            completed_updates=update, world_size=1, resumable=True, training_backend='verl',
            config_hash=canonical_hash(config), data_identity=data_identity, exported_model=export_model,
        ))
        pending.rename(folder)
    for previous in folder.parent.glob('update_*'):
        marker = previous / 'checkpoint.complete.json'
        if previous != folder and not previous.is_symlink() and marker.is_file():
            info = json.loads(marker.read_text())
            if info.get('training_backend') == 'verl' and info['completed_updates'] < update and not info['exported_model']:
                shutil.rmtree(previous)


def restore_update(engine, resume, output, config, data_identity, data_rng, generator):
    resume = Path(resume)
    marker = json.loads((resume / 'checkpoint.complete.json').read_text())
    saved = json.loads((resume / 'run_config.json').read_text())
    if (marker.get('training_backend') != 'verl' or not marker['resumable'] or marker['world_size'] != 1
            or marker['config_hash'] != canonical_hash(saved) or marker['data_identity'] != data_identity):
        raise ValueError('Resume needs a complete matching single-GPU verl checkpoint')
    completed = marker['completed_updates']
    validate_resume_config(saved, config, completed)
    metrics = output / 'metrics.jsonl'
    if metrics.exists() and any(json.loads(line)['update'] > completed for line in metrics.read_text().splitlines()):
        raise ValueError('Run log is newer than the requested checkpoint')
    engine.load_checkpoint(str(resume), del_local_after_load=False)
    state = torch.load(resume / 'sampling_state.pt', map_location='cpu', weights_only=True)
    data_rng.setstate(state['data_rng'])
    generator.set_state(state['rollout_rng'])
    copy_resume_metrics(resume, output, completed)
    return completed


def train(config, output, device_name, resume=None, stop_after_updates=None):
    config = validate_training_config(config)
    if device_name == 'cpu' or not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('verl OPD requires one CUDA rank')
    status = assets_status(config, ROOT)
    if not status['ready']:
        raise ValueError(f'Training assets are incomplete: {status}')

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
    configure_cpu_threads()
    seed_everything(config['seed'])
    with (output / 'run.lock').open('a') as lock, TemporaryDirectory(prefix='.dist-', dir=output) as rendezvous:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and ((output / 'metrics.jsonl').exists() or (output / 'checkpoints').exists()):
            raise FileExistsError('Choose a new output or resume the existing verl run')
        dist.init_process_group('nccl', init_method=(Path(rendezvous) / 'store').as_uri(),
                                rank=0, world_size=1, device_id=device)
        try:
            with RunLogger(output / 'events_rank0.jsonl', output / 'console_rank0.log', 'train', 0) as observer:
                with observer.stage('training_run', echo=True, training_backend='verl', run_name=config['run_name']):
                    return train_updates(config, output, device, observer, resume, stop_after_updates)
        finally:
            dist.destroy_process_group()


def collect_samples(engine, student, batcher, config, records, indices, update, generator, output, observer):
    count = config['rollout']['responses_per_prompt']
    pairs = [(records[index], sample) for index in indices for sample in range(count)]
    if batcher is not None:
        batcher.prepare(records, indices, 0, 1, update, generator)
        return [(record, sample, batcher.pop(dict(id=record['id'], sample=sample))) for record, sample in pairs]

    selected = [records[index] for index in indices]
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    with TemporaryDirectory(prefix='.rlt_weights-', dir=output) as snapshot:
        with observer.stage('inference_weights_save', echo=True, update=update+1, weight_version=update):
            engine.module.module.save_pretrained(snapshot, state_dict=engine.module.state_dict())
        responses = generate_rlt_rollouts(student, snapshot, config, selected, update, generator, output, gpu, observer)
    samples = []
    for (record, sample), (ident, index, response, _) in zip(pairs, responses, strict=True):
        if (record['id'], sample) != (ident, index):
            raise RuntimeError('RAD-OPD rollout order mismatch')
        samples.append((record, sample, response))
    return samples


def train_updates(config, output, device, observer, resume, stop_after_updates):
    opt, algorithm, rollout, implementation = (config[k] for k in ('optimization', 'algorithm', 'rollout', 'implementation'))
    ragged = algorithm['student_policy'] == 'ragged'
    drop_repetitive = rollout.get('drop_repetitive', False)
    student_top_k = config.get('distillation', {}).get('student_top_k', 0)
    student_loops, teacher_loops = student_budget(config), algorithm['teacher_max_loops']
    precision = opt['mixed_precision']
    clip_grad = opt.get('gradient_clip_norm')
    model_dir = (ROOT / config['model']['path']).resolve()
    with observer.stage('model_load', echo=True, student_loops=student_loops, teacher_loops=teacher_loops):
        model = HFModelConfig(
            path=str(model_dir), trust_remote_code=True, use_remove_padding=False,
            enable_gradient_checkpointing=opt['gradient_checkpointing'],
            override_config=dict(attn_implementation='sdpa', model_config=dict(total_ut_steps=student_loops)),
        )
        engine = OuroOPDEngine(
            model, FSDPEngineConfig(
                fsdp_size=1, use_orig_params=True, use_remove_padding=False, use_torch_compile=False,
                # Ragged replay calls each Ouro layer's forward to pass its explicit KV.
                wrap_policy={'disable': True} if ragged else {},
                mixed_precision=dict(param_dtype='fp32', reduce_dtype='fp32', buffer_dtype='fp32'),
            ), FSDPOptimizerConfig(
                lr=opt['learning_rate'], weight_decay=opt['weight_decay'], betas=tuple(opt['betas']),
                override_optimizer_config=dict(eps=opt['eps']), total_training_steps=opt['updates'],
                lr_warmup_steps=opt['warmup_steps'], clip_grad=float('inf') if clip_grad is None else clip_grad,
            ), CheckpointConfig(), config=config,
        )
        engine.initialize()
        student = OuroBackend(engine.module, precision)
        teacher, _ = load_ouro(model_dir, 'cpu', precision, gradient_checkpointing=False)
        teacher.model.eval().requires_grad_(False)
    tokenizer = model.tokenizer
    with observer.stage('data_prepare', echo=True):
        records, report = prepare_training_records(config, tokenizer, ROOT, observer=observer)
    write_json(output / 'resolved_config.json', config)
    write_json(output / 'data_report.json', report)
    data_identity = report['usable_prompt_hash']
    seed_everything(rank_seed(config['seed'], 0))
    data_rng = random.Random(config['seed'])
    generator = torch.Generator(device=device).manual_seed(rank_seed(config['seed'], 0))
    completed = restore_update(engine, resume, output, config, data_identity, data_rng, generator) if resume else 0
    final_update = min(opt['updates'], stop_after_updates) if stop_after_updates else opt['updates']
    batcher = None if ragged else RolloutBatcher(student, config, output, 0, observer)
    teacher_head = teacher.model.lm_head
    readout_loss = reverse_kl
    if student_top_k:
        readout_loss = partial(student_topk_reverse_kl, top_k=student_top_k, policy_config=DistillationLossConfig(
            loss_mode='k1', use_task_rewards=False, use_policy_gradient=True,
        ))

    def readout(student, states, targets):
        return readout_loss(student, teacher_head, states, targets, implementation['readout_chunk_size'],
                            implementation['checkpoint_readout'])

    begin = time.perf_counter()
    try:
        for rollout_batch in range(completed + 1, final_update + 1):
            update = completed
            step = update + 1
            start = time.perf_counter()
            with observer.stage('update', echo=True, update=step, total_updates=opt['updates'],
                                rollout_batch=rollout_batch):
                indices = sample_rollout_indices(data_rng, len(records), rollout['prompts_per_batch'])
                with observer.stage('training_state_offload', update=step):
                    engine.to('cpu')
                    gc.collect()
                    torch.cuda.empty_cache()
                    observer.event('training_state_offloaded', update=step,
                                   hf_cuda_allocated_bytes=torch.cuda.memory_allocated(device))
                generated = collect_samples(engine, student, batcher, config, records, indices, update,
                                            generator, output, observer)
                dropped = set()
                samples = generated
                if drop_repetitive:
                    dropped = {(record['id'], sample) for record, sample, response in generated
                               if has_contiguous_repetition(response.token_ids)}
                    samples = [(record, sample, response) for record, sample, response in generated
                               if (record['id'], sample) not in dropped]
                    observer.event('rollout_repetition_filter', echo=True, update=step, rollout_batch=rollout_batch,
                                   generated_responses=len(generated), kept_responses=len(samples),
                                   dropped_samples=sorted(dropped))
                if not samples:
                    observer.event('update_skipped', echo=True, update=step, rollout_batch=rollout_batch,
                                   reason='all_rollouts_repetitive')
                    continue
                with observer.stage('teacher_forward_batch', echo=True, update=step, teacher_loops=teacher_loops):
                    teacher.model.to(device)
                    batch = build_batch(samples, teacher, teacher_loops, ragged)
                    teacher.model.to('cpu')
                    teacher_head.to(device)
                with observer.stage('verl_train_batch', echo=True, update=step, responses=len(samples)):
                    engine.to('cuda')
                    with engine.train_mode():
                        result = engine.train_batch(batch, readout)
                    teacher_head.to('cpu')
                    gradient_norm = float(result['metrics']['grad_norm'])
                    if not math.isfinite(gradient_norm):
                        raise FloatingPointError('Nonfinite OPD gradient norm')
                    loss = sum(result['loss'])
                    del result, batch
                row = dict(update=step, mean_response_loss=loss, gradient_norm=gradient_norm,
                           responses=len(samples),
                           response_tokens=sum(len(response.token_ids) for _, _, response in samples),
                           truncated_responses=sum(not response.reached_eos for _, _, response in samples),
                           student_executed_loops=None if ragged else student_loops,
                           teacher_executed_loops=teacher_loops,
                           teacher_weight_version='initial', teacher_distribution='full_vocab',
                           learning_rate=engine.optimizer.param_groups[0]['lr'], seconds=time.perf_counter() - start)
                if student_top_k:
                    row.update(teacher_distribution='student_top_k', distillation_loss='reverse_kl_policy_gradient',
                               student_top_k=student_top_k)
                if drop_repetitive:
                    row.update(generated_responses=len(generated), dropped_repetitive_responses=len(dropped))
                if ragged:
                    depth_sum = sum(sum(response.exit_depths[1:]) for _, _, response in samples)
                    decode_tokens = row['response_tokens'] - len(samples)
                    row['mean_rollout_decode_depth'] = depth_sum / decode_tokens if decode_tokens else None
                engine.lr_scheduler_step()
                model_due, resume_due = checkpoint_due(implementation, step, final_update)
                if model_due or resume_due:
                    with observer.stage('checkpoint_save', echo=True, update=step, export_model=model_due):
                        save_update(engine, output, config, step, data_identity, data_rng, generator, model_due)
                if implementation.get('write_rollout_records', True):
                    for record, sample, response in generated:
                        entry = dict(
                            update=step, id=record['id'], sample=sample, problem_sha256=record['problem_sha256'],
                            tokens=response.token_ids, reached_eos=response.reached_eos,
                            text=tokenizer.decode(response.token_ids) if implementation['write_rollout_text'] else None,
                            student_exit_depths=response.exit_depths, executed_token_loops=response.executed_token_loops,
                        )
                        if ragged:
                            entry['exit_threshold'] = sample_training_threshold(
                                algorithm['rad_tau'], config['seed'], record['problem_sha256'], update)
                        if drop_repetitive:
                            entry['dropped_for_repetition'] = (record['id'], sample) in dropped
                        append_jsonl(output / 'rollouts_rank0.jsonl', entry)
                append_jsonl(output / 'metrics.jsonl', row)
                observer.event('update_metrics', echo=True, update=step, metrics=row)
                completed = step
    finally:
        if batcher is not None:
            batcher.close()
    status = 'completed' if completed == opt['updates'] else 'stopped_at_requested_update'
    if completed < final_update:
        status = 'rollout_batches_exhausted'
    summary = dict(status=status,
                   completed_updates=completed, configured_updates=opt['updates'], training_backend='verl',
                   rollout_backend=implementation['rollout_backend'], teacher_backend='hf',
                   data_report=report, seconds=time.perf_counter() - begin)
    write_json(output / 'summary.json', summary)
    return summary
