"""The default must keep real early stopping and the full teacher distribution."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from ep_loop.config import DEFAULT_CONFIG, load_config, validate_config, validate_training_config
from ep_loop.execution import execution_mode

ROOT=Path(__file__).resolve().parents[1]


class ExecutionModeTests(unittest.TestCase):
    def test_default_and_optional_profiles_are_explicit(self):
        for path,mode,backend,k in [
            (DEFAULT_CONFIG,'hf_rad_opd','vllm-rlt',None),
            (ROOT/'configs/hf_dynamic_js.json','hf_dynamic','hf',None),
            (ROOT/'configs/e_dynamic_js_vllm_top20.json','vllm_top20','vllm',20),
            (ROOT/'configs/e_dynamic_js_hf_top20.json','hf_top20','hf',20),
        ]:
            config=validate_config(load_config(path))
            self.assertEqual(execution_mode(config),mode)
            self.assertEqual(config['implementation']['rollout_backend'],backend)
            self.assertEqual(config['algorithm']['teacher_top_k'],k)
        default=load_config(DEFAULT_CONFIG)
        self.assertEqual(default['algorithm']['teacher_distribution'],'full_vocab')
        self.assertEqual(default['algorithm']['student_policy'],'ragged')
        self.assertIsNone(default['algorithm']['student_loops'])

    def test_approximation_cannot_be_labeled_as_the_full_default(self):
        config=load_config(DEFAULT_CONFIG)
        config['algorithm'].update(teacher_top_k=20,teacher_distribution='top20_original_mass_uniform_tail')
        with self.assertRaisesRegex(ValueError,'full-vocabulary'):
            validate_config(config)
        config=load_config(ROOT/'configs/e_dynamic_js_vllm_top20.json')
        config['implementation']['rollout_backend']='hf'
        with self.assertRaisesRegex(ValueError,'rollout_backend=vllm'):
            validate_config(config)

    def test_historical_explicit_approximation_keeps_its_identity(self):
        config=load_config(ROOT/'configs/e_dynamic_js_vllm_top20.json')
        del config['implementation']['execution_mode']
        self.assertEqual(execution_mode(validate_config(config)),'vllm_top20')
        config['implementation']['rollout_backend']='hf'
        self.assertEqual(execution_mode(validate_config(config)),'hf_top20')

    def test_only_verl_training_configs_are_runnable(self):
        for name, backend in (('loopopd', 'vllm'), ('rad_opd_pilot', 'vllm-rlt')):
            config = validate_training_config(load_config(ROOT / 'configs' / f'{name}.json'))
            self.assertEqual(config['implementation']['training_backend'], 'verl')
            self.assertEqual(config['implementation']['rollout_backend'], backend)
            self.assertEqual(config['implementation']['teacher_backend'], 'hf')
        for name in ('vllm_fixed_top_n', 'hf_dynamic_js'):
            config = validate_config(load_config(ROOT / 'configs' / f'{name}.json'))
            with self.assertRaisesRegex(ValueError, 'Training uses verl'):
                validate_training_config(config)

    def test_fast_evaluator_default_delegates_before_loading_vllm(self):
        from scripts.evaluate_fastpath import main
        arguments=['evaluate_fastpath.py','--data','unused.jsonl','--output','unused_output.jsonl',
                   '--gpus','3,2','--device','cpu','--smoke']
        with patch.object(sys,'argv',arguments),patch('os.execve') as replace:
            main()
        executable,command,environment=replace.call_args.args
        self.assertEqual(executable,sys.executable)
        self.assertTrue(command[2].endswith('evaluate_stage_distillation.py'))
        self.assertEqual(environment['CUDA_VISIBLE_DEVICES'],'3')
        self.assertIn('--smoke',command)


if __name__=='__main__':
    unittest.main()
