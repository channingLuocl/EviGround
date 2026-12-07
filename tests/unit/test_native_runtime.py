"""Native runs reject old inputs and report measured wall time separately."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eviground.evaluation.runtime import gpu_sample, observe_batch


class NativeRuntimeTests(unittest.TestCase):
    def test_gpu_collection_failure_remains_explicit(self):
        with patch('eviground.evaluation.runtime.subprocess.run', side_effect=FileNotFoundError('no GPU')):
            record = gpu_sample()
        self.assertIn('error', record)
        self.assertNotIn('gpus', record)

    def test_batch_throughput_uses_new_results_and_measured_wall_time(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'EVIGROUND_MONITOR_GPU': '0'}):
            results = [1]
            with observe_batch(root, lambda: len(results)):
                results.extend([2, 3])
            record = json.loads(next((Path(root) / 'batch_executions').glob('*.json')).read_text())
        self.assertEqual(record['processed_increment'], 2)
        self.assertGreater(record['wall_time_s'], 0)
        self.assertAlmostEqual(record['throughput_samples_per_s'], 2 / record['wall_time_s'])
        self.assertTrue(record['complete'])


if __name__ == '__main__':
    unittest.main()
