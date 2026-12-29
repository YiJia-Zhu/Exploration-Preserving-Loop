"""Unit tests for decoupled cost-aware gate co-adaptation fixes in verl_training."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from ep_loop.config import load_config, validate_config
from ep_loop.fastpath.verl_training import (
    OuroOPDEngine,
    _gate_grad_and_metrics,
    build_batch,
    opd_forward,
    reverse_kl,
)
from ep_loop.inference import GeneratedResponse
from ep_loop.ouro import OuroBackend, tiny_ouro
from ep_loop.ragged import replay_trace
from ep_loop.repetition import REPETITION_FINISH_REASON


ROOT = Path(__file__).resolve().parents[1]


class CostGateBugfixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.template = tiny_ouro(ROOT / "models/Ouro-1.4B-Thinking")

    def backend(self):
        return OuroBackend(copy.deepcopy(self.template.model), "none")

    def test_config_validates_new_gate_fields(self):
        cfg = load_config(ROOT / "configs/rad_opd_cost_gate.json")
        cfg["algorithm"]["gate_clip_grad"] = 1.0
        cfg["algorithm"]["gate_min_threshold"] = 0.8
        cfg["algorithm"]["gate_beta_warmup_steps"] = 16
        validate_config(cfg)

        bad = copy.deepcopy(cfg)
        bad["algorithm"]["gate_clip_grad"] = 0.0
        with self.assertRaises(ValueError):
            validate_config(bad)

        bad = copy.deepcopy(cfg)
        bad["algorithm"]["gate_min_threshold"] = 1.5
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_build_batch_filters_repetition_keeps_full_eos_and_caps_only_length(self):
        teacher = self.backend()
        teacher.model.eval()
        record = {"id": "q1", "input_ids": [1, 5, 7]}

        def make_resp(n_tok, reason):
            return GeneratedResponse(
                token_ids=[10 + (i % 20) for i in range(n_tok)],
                reached_eos=(reason == "stop"),
                finish_reason=reason,
                exit_depths=[4] + [2] * (n_tok - 1),
                executed_token_loops=4 * 3 + 2 * (n_tok - 1),
            )

        samples = [
            (record, 0, make_resp(12, "stop")),                    # normal EOS -> full 11 decode pos
            (record, 1, make_resp(12, "length")),                  # length-truncated -> capped to 4
            (record, 2, make_resp(12, REPETITION_FINISH_REASON)),  # repetition -> strictly 0
            (record, 3, make_resp(12, "stop")),                    # low threshold -> strictly 0
        ]
        batch = build_batch(
            samples,
            teacher,
            loops=4,
            ragged=True,
            gate_max_truncated_tokens=4,
            rollout_thresholds=[1.0, 0.8, 1.0, 0.2],
            gate_min_threshold=0.5,
        )
        self.assertEqual(batch["gate_max_positions"].tolist(), [11, 4, 0, 0])
        self.assertEqual(batch["gate_enabled"].tolist(), [True, True, False, False])

    def test_gate_uses_frozen_teacher_head_not_student_head(self):
        student = self.backend()
        teacher = self.backend()
        student.model.eval()
        teacher.model.eval()
        # Perturb student lm_head with non-constant noise so student.head != teacher.head
        with torch.no_grad():
            g = torch.Generator().manual_seed(99)
            student.model.lm_head.weight.add_(torch.randn(student.model.lm_head.weight.shape, generator=g) * 0.5)

        ids = torch.tensor([[1, 5, 7, 11, 13, 17, 19, 23]])
        exits = torch.tensor([4, 1, 2, 3, 2, 4])
        first = 2
        with torch.no_grad():
            t_states = teacher.response_trace(ids, 4, first).states[-1]
            s_trace = replay_trace(student, ids, 4, first, exits, return_all_states=True)

        gw_t, gb_t, m_t = _gate_grad_and_metrics(
            student, teacher.head, s_trace.all_states, t_states,
            beta=0.01, temperature=0.05, chunk_size=4, gate_max_positions=10,
        )
        gw_s, gb_s, m_s = _gate_grad_and_metrics(
            student, student.head, s_trace.all_states, t_states,
            beta=0.01, temperature=0.05, chunk_size=4, gate_max_positions=10,
        )
        self.assertEqual(m_t["gate_positions"], 5)  # 6 response tokens minus pos 0
        self.assertNotAlmostEqual(m_t["gate_loss"], m_s["gate_loss"], places=4)
        self.assertFalse(torch.allclose(gw_t, gw_s))

    def test_backbone_loss_and_grad_strictly_decoupled_from_gate(self):
        s_plain = self.backend()
        s_gate = self.backend()
        teacher = self.backend()
        s_plain.model.model.early_exit_gate.requires_grad_(False)
        s_gate.model.model.early_exit_gate.requires_grad_(False)
        teacher.model.eval().requires_grad_(False)

        ids = torch.tensor([[1, 5, 7, 11, 13, 17, 19, 23]])
        exits = torch.tensor([4, 1, 2, 3, 2, 4])
        first = 2
        with torch.no_grad():
            t_states = teacher.response_trace(ids, 4, first).states[-1]

        def readout(stu, states, targets):
            return reverse_kl(stu, teacher.head, states, targets, chunk_size=4, checkpoint_readout=False)

        loss_plain = opd_forward(
            s_plain.model, ids, t_states, exits, readout,
            loops=4, precision="none", detach_reused=False, gate_co_adapt=False,
        ).mean()
        loss_plain.backward()

        loss_gate, all_states, kv_loss, kv_metrics = opd_forward(
            s_gate.model, ids, t_states, exits, readout,
            loops=4, precision="none", detach_reused=False, gate_co_adapt=True,
        )
        self.assertIsNone(kv_loss)
        self.assertIsNone(kv_metrics)
        loss_gate = loss_gate.mean()
        loss_gate.backward()

        gw, gb, metrics = _gate_grad_and_metrics(
            s_gate, teacher.head, all_states, t_states,
            beta=0.01, temperature=0.05, chunk_size=4, gate_max_positions=10,
        )
        self.assertIsNotNone(gw)
        self.assertIsNotNone(gb)
        self.assertEqual(metrics["gate_positions"], 5)
        self.assertAlmostEqual(loss_plain.item(), loss_gate.item(), places=6)
        self.assertIsNone(s_gate.model.model.early_exit_gate.weight.grad)
        for (n1, p1), (n2, p2) in zip(
            s_plain.model.named_parameters(), s_gate.model.named_parameters(), strict=True
        ):
            self.assertEqual(n1, n2)
            if p1.grad is None:
                self.assertIsNone(p2.grad)
            else:
                torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-6)

    def test_gate_optimizer_step_clips_averages_and_serializes_with_weights_only(self):
        cfg = load_config(ROOT / "configs/rad_opd_cost_gate.json")
        cfg["algorithm"]["gate_clip_grad"] = 0.5
        engine = OuroOPDEngine.__new__(OuroOPDEngine)
        engine.opd_config = cfg
        engine.optimizer_config = type("Opt", (), {"weight_decay": 0.01})()
        engine.module = self.backend().model
        engine.module.model.early_exit_gate.requires_grad_(False)
        engine.gate_optimizer = None
        engine.reset_gate_step(beta=0.01, teacher_readout=None)

        gate = engine._gate_module()
        before_w = gate.weight.detach().clone()
        before_b = gate.bias.detach().clone()
        engine._gate_w_grad = torch.full_like(gate.weight, 10.0)
        engine._gate_b_grad = torch.full_like(gate.bias, 10.0)
        engine._gate_valid_count = 2
        engine._gate_step_metrics = [
            dict(gate_loss=1.2, gate_expected_depth=1.9, gate_p1=0.3, gate_p2=0.5, gate_p3=0.15, gate_p4=0.05, gate_positions=100),
            dict(gate_loss=0.0, gate_expected_depth=None, gate_p1=None, gate_p2=None, gate_p3=None, gate_p4=None, gate_positions=0),
            dict(gate_loss=0.8, gate_expected_depth=2.1, gate_p1=0.2, gate_p2=0.5, gate_p3=0.25, gate_p4=0.05, gate_positions=100),
        ]
        metrics = engine.step_gate_optimizer()
        self.assertEqual(metrics["gate_active_responses"], 2)
        self.assertAlmostEqual(metrics["gate_loss_mean"], 1.0, places=6)
        self.assertAlmostEqual(metrics["gate_expected_depth_mean"], 2.0, places=6)
        self.assertGreater(metrics["gate_grad_norm"], 0.5)
        self.assertFalse(torch.allclose(before_w, gate.weight))
        self.assertFalse(torch.allclose(before_b, gate.bias))
        self.assertIsNone(gate.weight.grad)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            torch.save({"gate_optimizer": engine.gate_optimizer.state_dict()}, path)
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            engine.gate_optimizer.load_state_dict(loaded["gate_optimizer"])

    def test_kv_align_config_capture_and_gradient_reduces_vdist1(self):
        cfg = load_config(ROOT / "configs/rad_opd_kv_align.json")
        validate_config(cfg)

        teacher = self.backend()
        student = self.backend()
        teacher.model.eval().requires_grad_(False)
        student.model.train()
        student.model.model.early_exit_gate.requires_grad_(False)

        record = {"id": "q_kv", "input_ids": [1, 5, 7]}
        samples = [
            (
                record,
                0,
                GeneratedResponse(
                    token_ids=[11, 13, 17, 19, 23, 29],
                    reached_eos=True,
                    finish_reason="stop",
                    exit_depths=[4, 1, 2, 1, 3, 4],
                    executed_token_loops=23,
                ),
            ),
            (
                record,
                1,
                GeneratedResponse(
                    token_ids=[11, 13, 17, 19, 23, 29],
                    reached_eos=False,
                    finish_reason=REPETITION_FINISH_REASON,
                    exit_depths=[4, 1, 1, 1, 1, 1],
                    executed_token_loops=17,
                ),
            ),
        ]
        batch = build_batch(
            samples,
            teacher,
            loops=4,
            ragged=True,
            kv_align_weight=0.25,
            kv_align_scope="exited_d1",
            kv_align_max_positions=10,
        )
        # Sample 0 has two d=1 decode exits (indices 1 and 3); sample 1 is repetition -> count 0.
        self.assertEqual(batch["kv_align_count"].tolist(), [2, 0])
        self.assertEqual(batch["kv_align_positions"][0].tolist(), [1, 3])
        self.assertEqual(tuple(batch["teacher_v4"][0].shape), (2, 2, 4, 8))

        ids = batch["input_ids"][0][None]
        exits = batch["exit_depths"][0]
        kv_pos = batch["kv_align_positions"][0]
        t_k4 = batch["teacher_k4"][0]
        t_v4 = batch["teacher_v4"][0]
        first = ids.shape[1] - len(exits)

        opt = torch.optim.SGD(
            [p for p in student.model.parameters() if p.requires_grad], lr=0.1
        )
        trace0 = replay_trace(
            student, ids, 4, first, exits,
            kv_align_positions=kv_pos, teacher_k4=t_k4, teacher_v4=t_v4, kv_align_k_weight=0.5,
        )
        self.assertIsNotNone(trace0.kv_align_loss)
        self.assertGreater(trace0.kv_align_metrics["kv_vdist1"], 0.0)
        opt.zero_grad()
        trace0.kv_align_loss.backward()
        self.assertIsNotNone(student.model.model.layers[0].self_attn.v_proj.weight.grad)
        self.assertIsNotNone(student.model.model.layers[0].self_attn.k_proj.weight.grad)
        opt.step()

        with torch.no_grad():
            trace1 = replay_trace(
                student, ids, 4, first, exits,
                kv_align_positions=kv_pos, teacher_k4=t_k4, teacher_v4=t_v4, kv_align_k_weight=0.5,
            )
        self.assertLess(trace1.kv_align_metrics["kv_vdist1"], trace0.kv_align_metrics["kv_vdist1"])

    def test_refresh_layer0_kv_changes_deep_readouts_and_preserves_gradients(self):
        cfg = load_config("configs/rad_opd.json")
        cfg["algorithm"]["refresh_layer0_kv"] = True
        validate_config(cfg)

        bad = copy.deepcopy(cfg)
        bad["algorithm"]["refresh_layer0_kv"] = "yes"
        with self.assertRaises(ValueError):
            validate_config(bad)

        torch.manual_seed(9)
        student = self.backend()
        student.model.train()
        ids = torch.tensor([[1, 5, 7, 11, 13, 17, 19]], dtype=torch.long)
        exits = torch.tensor([4, 1, 1, 3, 4], dtype=torch.long)
        first = ids.shape[1] - len(exits)

        tr_raw = replay_trace(student, ids, 4, first, exits, refresh_layer0_kv=False)
        tr_ref = replay_trace(student, ids, 4, first, exits, refresh_layer0_kv=True)
        # Position 0 (prefill) and d=1 positions before any deep loop depend on Loop 1;
        # deep positions (indices 3, 4) attend to refreshed Layer 0 KV from d=1 tokens -> must differ.
        self.assertTrue(torch.allclose(tr_raw.states[-1][1], tr_ref.states[-1][1], atol=1e-6))
        self.assertGreater((tr_raw.states[-1][3:] - tr_ref.states[-1][3:]).abs().max().item(), 1e-4)

        # Gradients from deep-loop readout must reach Layer 0 K/V projections AND upstream Layer 1 (via h^(1))!
        student.model.zero_grad()
        tr_ref.states[-1][3:].pow(2).mean().backward()
        self.assertIsNotNone(student.model.model.layers[0].self_attn.k_proj.weight.grad)
        self.assertIsNotNone(student.model.model.layers[0].self_attn.v_proj.weight.grad)
        self.assertGreater(student.model.model.layers[0].self_attn.v_proj.weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
