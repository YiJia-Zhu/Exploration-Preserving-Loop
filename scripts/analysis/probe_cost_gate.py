"""Offline gate-routing, KV-maturity, and counterfactual-replay probe for looped LMs.

Self-contained script (torch + numpy + transformers only) that measures:
1. Per-depth JS/KL/Top-1 error and layer-averaged V-cache cosine distance vs 4-loop teacher.
2. KV-maturity decoupling on low-readout-error tokens.
3. Native frozen gate correlation and threshold sweep vs Fixed-2.
4. Oracle (Avg Loop, JS, KL, Top-1) frontier under JS, KL, and JS+KV costs.
5. Counterfactual self-KV bias in Ragged replay for d=1 exited tokens.
6. Held-out validation comparison of:
   - Gate architectures: shared_linear (native), shared_linear_loop_bias, per_loop_linear
   - Gate losses: soft Boltzmann forward-KL vs lookahead BCE
   - Exact deterministic stick-breaking CDF evaluation at tau in {0.20, 0.50, 0.80}.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


class CaptureReplayKV:
    """Minimal per-round KV handler matching Ouro's ReplayRoundKV + capturing V tensors."""

    def __init__(self, previous, live, capture_v_slice=None):
        self.previous = previous
        self.live = live
        self.effective = []
        self.capture_v_slice = capture_v_slice
        self.captured_v = []

    def update(self, keys, values, layer_idx, *args, **kwargs):
        pair = keys, values
        if self.previous:
            start = len(self.effective)
            prior = self.previous[start:start + 2]
            pair = tuple(
                torch.where(self.live, current, old)
                for current, old in zip(pair, prior, strict=True)
            )
        self.effective.extend(pair)
        if self.capture_v_slice is not None:
            # pair[1] has shape [1, n_kv_heads, seq_len, head_dim]
            v = pair[1][0, :, self.capture_v_slice:, :].transpose(0, 1).reshape(-1, pair[1].shape[1] * pair[1].shape[3])
            self.captured_v.append(v.detach())
        return pair


@torch.no_grad()
def run_ouro_4loop(model, input_ids, first, exit_depths=None, *, full_kv=True, capture_v=False):
    """Run 4 loops through OuroModel, returning per-depth response states [4, N, H] and optional V."""
    backbone = model.model
    loops = 4
    positions = torch.arange(input_ids.shape[1], device=input_ids.device)
    hidden = backbone.embed_tokens(input_ids)
    rotary = backbone.rotary_emb(hidden, positions[None])
    if full_kv or exit_depths is None:
        depths = input_ids.new_full(input_ids.shape, loops)
    else:
        depths = torch.cat((input_ids.new_full((first,), loops), exit_depths)).reshape(1, -1)

    previous = ()
    all_states = []
    all_v = []
    for depth in range(loops):
        live = (depths >= depth + 1)[:, None, :, None]
        cache = CaptureReplayKV(previous, live, capture_v_slice=first if capture_v else None)
        for layer in backbone.layers:
            hidden = layer.forward(
                hidden,
                attention_mask=None,
                position_ids=positions[None],
                past_key_value=cache,
                cache_position=positions,
                position_embeddings=rotary,
                current_ut=depth,
            )
        hidden = backbone.norm(hidden)
        previous = cache.effective if depth + 1 < loops else ()
        all_states.append(hidden[0, first:].detach())
        if capture_v:
            # List of [N, kv_dim] across layers
            all_v.append(cache.captured_v)
    return torch.stack(all_states, dim=0), all_v


def bounded_js_and_kl(log_p, log_q):
    """Return symmetric JS, Reverse KL(p||q), and top-1 match."""
    log_two = math.log(2.0)
    log_m = torch.logaddexp(log_p, log_q) - log_two
    p = log_p.exp()
    q = log_q.exp()
    js = (0.5 * ((p * (log_p - log_m)).sum(-1) + (q * (log_q - log_m)).sum(-1))).clamp_min(0.0)
    rkl = (p * (log_p - log_q)).sum(-1).clamp_min(0.0)
    top1 = (log_p.argmax(-1) == log_q.argmax(-1)).float()
    return js, rkl, top1


@torch.no_grad()
def score_states(student_head, teacher_head, student_states, teacher_last_state, chunk_size=128):
    """Compute [N, 4] JS, RKL, Top-1 against teacher 4th loop."""
    n = student_states.shape[1]
    js_out = torch.empty((n, 4), dtype=torch.float32, device=student_states.device)
    rkl_out = torch.empty((n, 4), dtype=torch.float32, device=student_states.device)
    top1_out = torch.empty((n, 4), dtype=torch.float32, device=student_states.device)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        log_q = teacher_head(teacher_last_state[start:end]).float().log_softmax(-1)
        for d in range(4):
            log_p = student_head(student_states[d, start:end]).float().log_softmax(-1)
            js, rkl, top1 = bounded_js_and_kl(log_p, log_q)
            js_out[start:end, d] = js
            rkl_out[start:end, d] = rkl
            top1_out[start:end, d] = top1
    return js_out, rkl_out, top1_out


@torch.no_grad()
def compute_v_distance(all_v):
    """Compute [N, 4] layer-averaged cosine distance to depth-4 Value vectors."""
    n_layers = len(all_v[0])
    n_pos = all_v[0][0].shape[0]
    device = all_v[0][0].device
    v_dist = torch.zeros((n_pos, 4), dtype=torch.float32, device=device)
    for layer_idx in range(n_layers):
        v4 = F.normalize(all_v[3][layer_idx].float(), dim=-1)
        for d in range(3):
            vd = F.normalize(all_v[d][layer_idx].float(), dim=-1)
            v_dist[:, d] += (1.0 - (vd * v4).sum(-1)).clamp_min(0.0)
    v_dist /= float(n_layers)
    return v_dist


def stick_breaking_probs(logits_3):
    """logits_3: [N, 3] -> probs [N, 4], cdf [N, 3]."""
    hazards = torch.sigmoid(logits_3.float())
    h1, h2, h3 = hazards[:, 0], hazards[:, 1], hazards[:, 2]
    p1 = h1
    rem1 = 1.0 - h1
    p2 = rem1 * h2
    rem2 = rem1 * (1.0 - h2)
    p3 = rem2 * h3
    p4 = rem2 * (1.0 - h3)
    probs = torch.stack((p1, p2, p3, p4), dim=-1)
    cdf = torch.stack((p1, p1 + p2, p1 + p2 + p3), dim=-1)
    return probs, cdf


def deterministic_exits(cdf_3, tau):
    """Apply exact Ouro stick-breaking CDF threshold tau -> depths in {1,2,3,4}."""
    hit = cdf_3 >= tau
    any_hit = hit.any(dim=-1)
    first = hit.to(torch.long).argmax(dim=-1) + 1
    return torch.where(any_hit, first, torch.full_like(first, 4))


def summarize_exits(depths, js, rkl, top1):
    """Evaluate chosen 1-based depths [N] against per-depth errors [N, 4]."""
    idx = (depths - 1).long()
    rows = torch.arange(depths.shape[0], device=depths.device)
    sel_js = js[rows, idx].mean().item()
    sel_rkl = rkl[rows, idx].mean().item()
    sel_top1 = top1[rows, idx].mean().item()
    shares = [(depths == d).float().mean().item() for d in (1, 2, 3, 4)]
    return dict(
        avg_loop=depths.float().mean().item(),
        shares=shares,
        mean_js=sel_js,
        mean_rkl=sel_rkl,
        mean_top1=sel_top1,
    )


def spearman_corr(x, y):
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float((rx @ ry) / denom) if denom > 0 else 0.0


def binary_auroc(scores, labels):
    labels = labels.astype(np.int64)
    pos = labels.sum()
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    sum_pos = ranks[labels == 1].sum()
    return float((sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


class GateModule(nn.Module):
    def __init__(self, hidden_size, arch, init_weight=None, init_bias=None):
        super().__init__()
        self.arch = arch
        if arch == "shared_linear":
            self.head = nn.Linear(hidden_size, 1)
            if init_weight is not None:
                self.head.weight.data.copy_(init_weight)
                self.head.bias.data.copy_(init_bias)
        elif arch == "shared_linear_loop_bias":
            self.weight = nn.Parameter(init_weight.clone() if init_weight is not None else torch.zeros(1, hidden_size))
            base_b = float(init_bias.item()) if init_bias is not None else 0.0
            self.bias = nn.Parameter(torch.full((3,), base_b))
        elif arch == "per_loop_linear":
            self.heads = nn.ModuleList([nn.Linear(hidden_size, 1) for _ in range(3)])
            if init_weight is not None:
                for head in self.heads:
                    head.weight.data.copy_(init_weight)
                    head.bias.data.copy_(init_bias)
        else:
            raise ValueError(f"Unknown arch: {arch}")

    def forward(self, h3):
        # h3: [B, 3, H] -> logits [B, 3]
        if self.arch == "shared_linear":
            return self.head(h3).squeeze(-1)
        if self.arch == "shared_linear_loop_bias":
            return F.linear(h3, self.weight).squeeze(-1) + self.bias[None, :]
        return torch.cat([self.heads[d](h3[:, d, :]) for d in range(3)], dim=-1)


def fit_and_eval_gate(
    arch,
    loss_type,
    beta,
    temperature,
    h_tr,
    cost_tr,
    h_va,
    js_va,
    rkl_va,
    top1_va,
    init_w,
    init_b,
    *,
    epochs=25,
    batch_size=4096,
    lr=5e-3,
):
    device = h_tr.device
    hidden_size = h_tr.shape[-1]
    gate = GateModule(hidden_size, arch, init_w, init_b).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=1e-4)
    depths_vec = torch.arange(1, 5, device=device, dtype=torch.float32)

    with torch.no_grad():
        total_cost = cost_tr + beta * depths_vec[None, :]
        if loss_type == "boltzmann_fkl":
            oracle_q = (-total_cost / temperature).softmax(dim=-1)
        elif loss_type == "lookahead_bce":
            target_d = total_cost.argmin(dim=-1) + 1  # 1..4
        else:
            raise ValueError(loss_type)

    n = h_tr.shape[0]
    gen = torch.Generator(device=device).manual_seed(42)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            logits = gate(h_tr[idx])
            if loss_type == "boltzmann_fkl":
                probs, _ = stick_breaking_probs(logits)
                loss = -(oracle_q[idx] * probs.clamp_min(1e-12).log()).sum(-1).mean()
            else:
                td = target_d[idx]
                depth_grid = torch.arange(1, 4, device=device)[None, :]
                active = (depth_grid <= td[:, None]).float()
                labels = (depth_grid == td[:, None]).float()
                bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
                loss = ((bce * active).sum(-1) / active.sum(-1).clamp_min(1.0)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            opt.step()

    with torch.no_grad():
        va_logits = gate(h_va)
        va_probs, va_cdf = stick_breaking_probs(va_logits)
        expected_depth = (va_probs * depths_vec[None, :]).sum(-1).mean().item()
        expected_shares = va_probs.mean(0).tolist()
        by_tau = {}
        for tau in (0.20, 0.35, 0.50, 0.65, 0.80):
            exits = deterministic_exits(va_cdf, tau)
            by_tau[f"{tau:.2f}"] = summarize_exits(exits, js_va, rkl_va, top1_va)
    return dict(
        arch=arch,
        loss_type=loss_type,
        beta=beta,
        temperature=temperature,
        expected_depth=expected_depth,
        expected_shares=expected_shares,
        by_tau=by_tau,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--teacher-model", default=None)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-decode", type=int, default=2048)
    parser.add_argument("--counterfactual-traces", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False

    rows = [json.loads(line) for line in Path(args.inputs).read_text().splitlines() if line.strip()]
    print(f"Loaded {len(rows)} probe traces from {args.inputs}", flush=True)

    student = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.float32,
        attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True,
    ).to(device).eval()
    student.requires_grad_(False)

    same_teacher = (args.teacher_model is None) or (Path(args.teacher_model).resolve() == Path(args.model).resolve())
    if same_teacher:
        teacher = student
    else:
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model, trust_remote_code=True, torch_dtype=torch.float32,
            attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True,
        ).to(device).eval()
        teacher.requires_grad_(False)

    init_w = student.model.early_exit_gate.weight.detach().clone()
    init_b = student.model.early_exit_gate.bias.detach().clone()

    h_list, js_list, rkl_list, top1_list, vdist_list, split_list = [], [], [], [], [], []
    native_logits_list = []
    cf_diffs = {2: [], 3: [], 4: []}
    cf_abs_diffs = {2: [], 3: [], 4: []}

    for idx, row in enumerate(rows):
        prompt = row["input_ids"]
        resp = row["tokens"]
        n_dec = min(args.max_decode, len(resp) - 1)
        if n_dec < 8:
            continue
        ids = torch.tensor([prompt + resp[:n_dec]], dtype=torch.long, device=device)
        first = len(prompt) - 1

        s_states, s_v = run_ouro_4loop(student, ids, first, full_kv=True, capture_v=True)
        if same_teacher:
            t_last = s_states[3]
        else:
            t_states, _ = run_ouro_4loop(teacher, ids, first, full_kv=True, capture_v=False)
            t_last = t_states[3]

        # Exclude position 0 (prompt-final prefill prediction); keep decode positions 1..n_dec
        js, rkl, top1 = score_states(student.lm_head, teacher.lm_head, s_states[:, 1:], t_last[1:])
        v_dist = compute_v_distance(s_v)[1:]
        h3 = s_states[:3, 1:].transpose(0, 1).contiguous()  # [N, 3, H]
        with torch.no_grad():
            nat_logits = student.model.early_exit_gate(h3).squeeze(-1)  # [N, 3]

        # Optional counterfactual self-KV bias check on first K traces
        if idx < args.counterfactual_traces and "exit_depths" in row:
            exits = torch.tensor(row["exit_depths"][:n_dec + 1], dtype=torch.long, device=device)
            rag_states, _ = run_ouro_4loop(student, ids, first, exit_depths=exits, full_kv=False, capture_v=False)
            rag_js, _, _ = score_states(student.lm_head, teacher.lm_head, rag_states[:, 1:], t_last[1:])
            d1_mask = exits[1:] == 1
            if d1_mask.any():
                for d in (2, 3, 4):
                    diff = (rag_js[d1_mask, d - 1] - js[d1_mask, d - 1]).cpu().numpy()
                    cf_diffs[d].append(diff)
                    cf_abs_diffs[d].append(np.abs(diff))

        h_list.append(h3.to(torch.float16).cpu())
        js_list.append(js.cpu())
        rkl_list.append(rkl.cpu())
        top1_list.append(top1.cpu())
        vdist_list.append(v_dist.cpu())
        native_logits_list.append(nat_logits.cpu())
        split_list.append(torch.full((js.shape[0],), 1 if row.get("split") == "val" else 0, dtype=torch.int8))
        if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
            print(f"Collected {idx + 1}/{len(rows)} traces ({sum(x.shape[0] for x in js_list)} decode tokens)", flush=True)

    # Free backbone VRAM before gate fitting
    if not same_teacher:
        del teacher
    del student
    torch.cuda.empty_cache()

    H_all = torch.cat(h_list, dim=0)
    JS_all = torch.cat(js_list, dim=0)
    RKL_all = torch.cat(rkl_list, dim=0)
    TOP1_all = torch.cat(top1_list, dim=0)
    VD_all = torch.cat(vdist_list, dim=0)
    NAT_all = torch.cat(native_logits_list, dim=0)
    SPLIT_all = torch.cat(split_list, dim=0)

    tr_mask = SPLIT_all == 0
    va_mask = SPLIT_all == 1
    if va_mask.sum() == 0:
        n_tr = int(0.75 * H_all.shape[0])
        tr_mask = torch.arange(H_all.shape[0]) < n_tr
        va_mask = ~tr_mask

    # 1. Per-depth stats
    depth_stats = {}
    for d in range(4):
        js_np = JS_all[:, d].numpy()
        kl_np = RKL_all[:, d].numpy()
        vd_np = VD_all[:, d].numpy()
        depth_stats[f"d{d + 1}"] = dict(
            js_mean=float(js_np.mean()),
            js_q=np.quantile(js_np, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
            rkl_mean=float(kl_np.mean()),
            rkl_q=np.quantile(kl_np, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
            top1_mean=float(TOP1_all[:, d].mean().item()),
            v_dist_mean=float(vd_np.mean()),
            v_dist_q=np.quantile(vd_np, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
        )

    # 2. KV decoupling check at d=1
    js1 = JS_all[:, 0].numpy()
    vd1 = VD_all[:, 0].numpy()
    nat_p1 = torch.sigmoid(NAT_all[:, 0]).numpy()
    kv_decoupling = dict(
        spearman_js1_vdist1=spearman_corr(js1, vd1),
        vdist1_when_js1_lt_001=float(vd1[js1 < 0.01].mean()) if (js1 < 0.01).any() else None,
        frac_js1_lt_001=float((js1 < 0.01).mean()),
        vdist1_when_js1_lt_002=float(vd1[js1 < 0.02].mean()) if (js1 < 0.02).any() else None,
        frac_js1_lt_002=float((js1 < 0.02).mean()),
        vdist1_when_js1_lt_005=float(vd1[js1 < 0.05].mean()) if (js1 < 0.05).any() else None,
        frac_js1_lt_005=float((js1 < 0.05).mean()),
        vdist1_when_js1_ge_005=float(vd1[js1 >= 0.05].mean()) if (js1 >= 0.05).any() else None,
    )

    # 3. Native gate audit on val split
    nat_audit = dict(
        spearman_nat_p1_vs_neg_js1=spearman_corr(nat_p1, -js1),
        spearman_nat_p1_vs_neg_vdist1=spearman_corr(nat_p1, -vd1),
        auroc_nat_p1_for_js1_lt_002=binary_auroc(nat_p1, js1 < 0.02),
        auroc_nat_p1_for_js1_lt_005=binary_auroc(nat_p1, js1 < 0.05),
        val_sweep={},
    )
    _, nat_va_cdf = stick_breaking_probs(NAT_all[va_mask])
    for tau in (0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.40):
        exits = deterministic_exits(nat_va_cdf, tau)
        nat_audit["val_sweep"][str(tau)] = summarize_exits(
            exits, JS_all[va_mask], RKL_all[va_mask], TOP1_all[va_mask]
        )

    # Fixed-2 baseline on val
    fixed2_val = summarize_exits(
        torch.full((int(va_mask.sum()),), 2, dtype=torch.long),
        JS_all[va_mask], RKL_all[va_mask], TOP1_all[va_mask],
    )

    # 4. Oracle frontier on val (JS, RKL, JS + gamma*V)
    depths_vec = torch.arange(1, 5, dtype=torch.float32)
    oracle_js = {}
    for beta in (0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.012, 0.020, 0.030, 0.050):
        d_star = (JS_all[va_mask] + beta * depths_vec[None, :]).argmin(dim=-1) + 1
        oracle_js[str(beta)] = summarize_exits(d_star, JS_all[va_mask], RKL_all[va_mask], TOP1_all[va_mask])

    oracle_rkl = {}
    for beta in (0.005, 0.010, 0.020, 0.030, 0.050, 0.080, 0.120):
        d_star = (RKL_all[va_mask].clamp_max(2.0) + beta * depths_vec[None, :]).argmin(dim=-1) + 1
        oracle_rkl[str(beta)] = summarize_exits(d_star, JS_all[va_mask], RKL_all[va_mask], TOP1_all[va_mask])

    oracle_js_kv = {}
    for gamma in (0.10, 0.25):
        oracle_js_kv[str(gamma)] = {}
        comb = JS_all[va_mask] + gamma * VD_all[va_mask]
        for beta in (0.004, 0.008, 0.012, 0.020, 0.030):
            d_star = (comb + beta * depths_vec[None, :]).argmin(dim=-1) + 1
            oracle_js_kv[str(gamma)][str(beta)] = summarize_exits(
                d_star, JS_all[va_mask], RKL_all[va_mask], TOP1_all[va_mask]
            )

    # 5. Counterfactual self-KV bias
    cf_summary = {}
    for d in (2, 3, 4):
        if cf_diffs[d]:
            cat = np.concatenate(cf_diffs[d])
            acat = np.concatenate(cf_abs_diffs[d])
            cf_summary[f"d{d}"] = dict(
                n_d1_tokens=int(cat.size),
                mean_signed_js_diff=float(cat.mean()),
                mean_abs_js_diff=float(acat.mean()),
                q90_abs_js_diff=float(np.quantile(acat, 0.90)),
            )

    # 6. Offline gate fitting on GPU
    h_tr = H_all[tr_mask].to(device=device, dtype=torch.float32)
    h_va = H_all[va_mask].to(device=device, dtype=torch.float32)
    js_tr = JS_all[tr_mask].to(device=device)
    js_va = JS_all[va_mask].to(device=device)
    rkl_va = RKL_all[va_mask].to(device=device)
    top1_va = TOP1_all[va_mask].to(device=device)

    fits = []
    betas_fit = (0.002, 0.004, 0.006, 0.008, 0.012, 0.020, 0.030)
    for arch in ("shared_linear", "shared_linear_loop_bias", "per_loop_linear"):
        for beta in betas_fit:
            for temp in (0.01, 0.02, 0.05):
                fits.append(fit_and_eval_gate(
                    arch, "boltzmann_fkl", beta, temp,
                    h_tr, js_tr, h_va, js_va, rkl_va, top1_va, init_w, init_b,
                ))
            fits.append(fit_and_eval_gate(
                arch, "lookahead_bce", beta, None,
                h_tr, js_tr, h_va, js_va, rkl_va, top1_va, init_w, init_b,
            ))

    report = dict(
        model=args.model,
        teacher_model=args.teacher_model or args.model,
        n_traces=len(rows),
        n_train_tokens=int(tr_mask.sum()),
        n_val_tokens=int(va_mask.sum()),
        elapsed_seconds=round(time.perf_counter() - t0, 1),
        depth_stats=depth_stats,
        kv_decoupling=kv_decoupling,
        fixed2_val=fixed2_val,
        native_gate_audit=nat_audit,
        oracle_js_val=oracle_js,
        oracle_rkl_val=oracle_rkl,
        oracle_js_kv_val=oracle_js_kv,
        counterfactual_self_kv_bias=cf_summary,
        gate_fits=fits,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    # Concise stdout summary
    print("\n=== PROBE SUMMARY ===", flush=True)
    print(f"Tokens: train={report['n_train_tokens']}, val={report['n_val_tokens']}, elapsed={report['elapsed_seconds']}s")
    print(f"Fixed-2 (val): JS={fixed2_val['mean_js']:.5f}, RKL={fixed2_val['mean_rkl']:.5f}, Top1={fixed2_val['mean_top1']:.4f}")
    print(f"KV decoupling: spearman(JS1, Vdist1)={kv_decoupling['spearman_js1_vdist1']:.3f}, "
          f"frac(JS1<0.02)={kv_decoupling['frac_js1_lt_002']:.3f}, "
          f"Vdist1(JS1<0.02)={kv_decoupling['vdist1_when_js1_lt_002']:.4f} vs (>=0.05)={kv_decoupling['vdist1_when_js1_ge_005']:.4f}")
    print(f"Native gate: spearman(p1, -JS1)={nat_audit['spearman_nat_p1_vs_neg_js1']:.3f}, "
          f"AUROC(JS1<0.02)={nat_audit['auroc_nat_p1_for_js1_lt_002']:.3f}")
    print("\nOracle JS Frontier (val):")
    for b, st in oracle_js.items():
        s = st["shares"]
        print(f"  beta={float(b):.4f} | loop={st['avg_loop']:.3f} | p=({s[0]:.2f},{s[1]:.2f},{s[2]:.2f},{s[3]:.2f}) "
              f"| JS={st['mean_js']:.5f} ({st['mean_js']/fixed2_val['mean_js']:.2f}x F2) | RKL={st['mean_rkl']:.5f} | Top1={st['mean_top1']:.4f}")
    print("\nTop Gate Fits with val tau=0.50 Avg Loop in [1.75, 1.98] (sorted by val JS):")
    cands = [f for f in fits if 1.75 <= f["by_tau"]["0.50"]["avg_loop"] <= 1.98]
    cands.sort(key=lambda f: f["by_tau"]["0.50"]["mean_js"])
    for f in cands[:12]:
        m = f["by_tau"]["0.50"]
        s = m["shares"]
        l20 = f["by_tau"]["0.20"]["avg_loop"]
        l80 = f["by_tau"]["0.80"]["avg_loop"]
        print(f"  {f['arch']:23s} {f['loss_type']:13s} b={f['beta']:.4f} T={str(f['temperature']):4s} "
              f"| loop={m['avg_loop']:.3f} [{l20:.2f}/{m['avg_loop']:.2f}/{l80:.2f}] "
              f"| p=({s[0]:.2f},{s[1]:.2f},{s[2]:.2f},{s[3]:.2f}) "
              f"| JS={m['mean_js']:.5f} ({m['mean_js']/fixed2_val['mean_js']:.2f}x F2) "
              f"| RKL={m['mean_rkl']:.5f} | Top1={m['mean_top1']:.4f}")


if __name__ == "__main__":
    main()
