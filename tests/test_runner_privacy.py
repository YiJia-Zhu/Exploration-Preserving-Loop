"""Regression tests for minimal privacy-preserving runner export and conversion."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import runner_privacy as rp


class RunnerPrivacyTests(unittest.TestCase):
    def test_mappings_are_bijective(self):
        rp.validate_mappings()

    def test_export_audit_and_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'snap'
            dest.mkdir()
            exported = rp.export('HEAD', dest, verify=True)
            self.assertEqual(len(exported), len(rp.FILE_MAP) + 1)
            self.assertEqual(rp.audit_tree(dest), [])
            # Ensure research-only files are excluded
            self.assertFalse((dest / 'docs').exists())
            self.assertFalse((dest / 'tests').exists())
            self.assertFalse((dest / 'configs').exists())
            self.assertFalse((dest / 'ep_loop').exists())
            self.assertFalse((dest / 'scripts/runner_privacy.py').exists())
            self.assertTrue((dest / 'rtcore/engine/train_m12.py').is_file())
            self.assertTrue((dest / 'scripts/run_train.py').is_file())

    def test_translate_and_reverse_roundtrip(self):
        sample = (
            'File "rtcore/engine/train_m12.py", in step_forward_m12\n'
            '  run_route_replay()\n'
            'runs/exp/m1/ckpts/step_000078/ckpt.done.json\n'
            'step_log.jsonl\n'
        )
        restored = rp.translate_text(sample, reverse=True)
        self.assertIn('ep_loop/fastpath/verl_training.py', restored)
        self.assertIn('opd_forward', restored)
        self.assertIn('replay_trace', restored)
        self.assertIn('checkpoints/update_000078/checkpoint.complete.json', restored)
        self.assertIn('metrics.jsonl', restored)

    def test_sanitize_config_strips_paper_and_maps_paths(self):
        cfg = json.loads(subprocess.check_output([
            sys.executable, str(ROOT / 'scripts/runner_privacy.py'),
            'sanitize-config', str(ROOT / 'configs/rad_opd.json'), '--run-name', 'exp_test',
        ], text=True))
        self.assertNotIn('paper', cfg)
        self.assertEqual(cfg['run_name'], 'exp_test')
        self.assertEqual(cfg['data']['train_path'], 'data/pools/pool_8k.jsonl')
        self.assertEqual(cfg['evaluation']['data_path'], 'data/benchmarks/MATH-500/test.jsonl')
        self.assertEqual(cfg['implementation']['execution_mode'], 'hf_m1')

    def test_migrate_and_restore_run_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / 'legacy'
            ckpt = legacy / 'checkpoints/update_000078'
            (ckpt / 'huggingface').mkdir(parents=True)
            cfg = json.loads((ROOT / 'configs/rad_opd_legacy.json').read_text())
            cfg['data']['train_path'] = 'data/rad_opd/short_train_8k.jsonl'
            (ckpt / 'run_config.json').write_text(json.dumps(cfg))
            (ckpt / 'checkpoint.complete.json').write_text(json.dumps({
                'completed_updates': 78,
                'resumable': True,
                'exported_model': False,
                'training_backend': 'verl',
                'world_size': 1,
                'config_hash': 'old',
                'data_identity': 'abc',
            }))
            (ckpt / 'sampling_state.pt').write_bytes(b'rng')
            (ckpt / 'huggingface/config.json').write_text(json.dumps({'ep_loop_student_policy': 'ragged'}))
            (legacy / 'checkpoints/latest').symlink_to('update_000078')
            (legacy / 'metrics.jsonl').write_text('{"update": 78}\n')

            rp.migrate_legacy_run_dir(legacy, run_name='exp_m1')
            step_dir = legacy / 'ckpts/step_000078'
            self.assertTrue((step_dir / 'ckpt.done.json').is_file())
            self.assertTrue((step_dir / 'ckpt_cfg.json').is_file())
            self.assertTrue((step_dir / 'rng_state.pt').is_file())
            self.assertEqual(os.readlink(legacy / 'ckpts/latest'), 'step_000078')
            self.assertTrue((legacy / 'step_log.jsonl').is_file())
            saved_cfg = json.loads((step_dir / 'ckpt_cfg.json').read_text())
            done = json.loads((step_dir / 'ckpt.done.json').read_text())
            self.assertEqual(done['config_hash'], rp._canonical_hash(saved_cfg))
            self.assertNotIn('paper', saved_cfg)
            hf_cfg = json.loads((step_dir / 'huggingface/config.json').read_text())
            self.assertEqual(hf_cfg, {'rt_student_policy': 'ragged'})

            restored = root / 'restored'
            rp.restore_run_dir(legacy, restored)
            self.assertTrue((restored / 'checkpoints/update_000078/checkpoint.complete.json').is_file())
            self.assertTrue((restored / 'metrics.jsonl').is_file())
            self.assertEqual(os.readlink(restored / 'checkpoints/latest'), 'update_000078')


if __name__ == '__main__':
    unittest.main()
