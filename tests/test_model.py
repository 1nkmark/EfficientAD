import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HAS_TORCH = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH, 'PyTorch is not installed; run CPU integration in CI/server')
class ModelTests(unittest.TestCase):
    def test_both_pdn_sizes_and_frozen_teacher_gradient(self):
        import torch
        from braid.engine import EfficientAD, training_loss
        torch.set_num_threads(2)
        for size in ['small', 'medium']:
            model = EfficientAD(size)
            x = torch.randn(1, 3, 256, 256)
            with torch.no_grad():
                self.assertEqual(tuple(model.teacher(x).shape), (1, 384, 56, 56))
                self.assertEqual(tuple(model.student(x).shape), (1, 768, 56, 56))
            before = next(model.student.parameters()).detach().clone()
            optimizer = torch.optim.Adam(list(model.student.parameters()) + list(model.autoencoder.parameters()), lr=1e-4)
            loss = training_loss(model, x, x, x, .999)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()
            self.assertFalse(torch.equal(before, next(model.student.parameters())))
            self.assertTrue(all(p.grad is None for p in model.teacher.parameters()))

    def test_constant_calibration_is_rejected(self):
        from braid.engine import map_quantiles
        with self.assertRaisesRegex(ValueError, 'Constant'):
            map_quantiles([np.ones((4, 4))])

    @unittest.skipUnless(os.environ.get('EFFICIENTAD_TEST_WEIGHTS'), 'Full smoke requires verified teacher weights')
    def test_train_calibrate_checkpoint_evaluate_and_mismatch(self):
        import torch
        from braid.config import load_config
        from braid.data import prepare
        from braid.engine import train, Detector, evaluate
        torch.set_num_threads(2)
        config = load_config(Path(__file__).resolve().parents[1] / 'configs/dataset1_small.json')
        config.update(normal_dir='ok', anomaly_dir='ng', mode='resize', train_steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'ok').mkdir()
            (root / 'ng').mkdir()
            for i in range(12):
                a = np.random.default_rng(i).integers(0, 255, (64, 80, 3), dtype=np.uint8)
                Image.fromarray(a).save(root / 'ok' / f'{i:02d}.png')
            Image.new('RGB', (80, 64), 'red').save(root / 'ng/bad.png')
            m = prepare(config, root, root / 'work')
            auxiliary = root / 'auxiliary'
            auxiliary.mkdir()
            Image.new('RGB', (96, 96), 'green').save(auxiliary / 'example.png')
            weights = Path(os.environ['EFFICIENTAD_TEST_WEIGHTS'])
            path = train(config, m, root / 'work', weights, auxiliary, 'cpu')
            detector = Detector(path, m, 'cpu')
            result = evaluate(detector, root / 'evaluation', save_maps=True)
            self.assertEqual(result['normal_test_images'], 3)
            self.assertEqual(result['anomaly_test_images'], 1)
            self.assertTrue((root / 'evaluation/image_scores.csv').is_file())
            self.assertTrue(np.isfinite(detector.threshold))
            altered = {**m, 'roi': [0, 0, 40, 64]}
            with self.assertRaisesRegex(ValueError, 'manifest'):
                Detector(path, altered, 'cpu')
            # Resume in a new output directory; changing one auxiliary image must
            # fail even when the image count and experiment manifest are unchanged.
            Image.new('RGB', (96, 96), 'blue').save(auxiliary / 'example.png')
            with self.assertRaisesRegex(ValueError, 'penalty_sha256'):
                train(config, m, root / 'resume', weights, auxiliary, 'cpu',
                      resume=root / 'work/checkpoint.last.pt')
