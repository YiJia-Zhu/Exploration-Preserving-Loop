import unittest

from scripts.evaluate_paired_blocks import request_wave_size


class BlockWaveTests(unittest.TestCase):
    def test_fp32_short_wave_including_resumed_tail(self):
        for mode in ('r', 'f2', 'f4'):
            block = dict(mode=mode, slots=8, rlt_fp32=True)
            for pending in (1, 3, 4, 11, 50):
                with self.subTest(mode=mode, pending=pending):
                    size = request_wave_size(block, 24576, pending)
                    self.assertEqual(size, min(4, pending))
                    todo = list(range(100, 100 + pending))
                    waves = [todo[i:i+size] for i in range(0, pending, size)]
                    self.assertEqual([j for wave in waves for j in wave], todo)

    def test_existing_profiles(self):
        self.assertEqual(request_wave_size(dict(mode='r', slots=8, rlt_fp32=True), 81920, 50), 50)
        self.assertEqual(request_wave_size(dict(mode='f4', slots=8), 24576, 50), 50)
        self.assertEqual(request_wave_size(dict(mode='r', slots=4), 24576, 50), 12)
