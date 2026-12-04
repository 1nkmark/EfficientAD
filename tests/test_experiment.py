import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch
import io
import shlex
import tempfile
from contextlib import redirect_stdout


class ExperimentTests(unittest.TestCase):
    def test_phase1_anomaly_view_resizes_without_overwriting_raw(self):
        spec = importlib.util.spec_from_file_location(
            'prepare_phase1_anomaly_views',
            Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_phase1_anomaly_views.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'raw' / 'phase1_sample2' / 'synthetic_NG'
            output = root / 'processed' / 'phase1_sample2' / 'synthetic_NG'
            source.mkdir(parents=True)
            Image.new('RGB', (1200, 896), 'white').save(source / 'a.bmp')
            self.assertEqual(module.normalize_directory(source, output, (2448, 1718)), 1)
            with Image.open(source / 'a.bmp') as raw, Image.open(output / 'a.bmp') as derived:
                self.assertEqual(raw.size, (1200, 896))
                self.assertEqual(derived.size, (2448, 1718))

    def test_documented_commands_parse_and_end_with_gpu(self):
        m = self.module()
        text = (Path(__file__).resolve().parents[1] / 'docs/phase0-experiment-commands.md').read_text(encoding='utf-8')
        lines = [line for line in text.splitlines() if line.startswith('bash scripts/phase0.sh ')]
        self.assertGreaterEqual(len(lines), 16)
        for line in lines:
            argv = shlex.split(line)[2:]
            self.assertEqual(argv[-2:], ['--gpu', '0'])
            args = m.parser().parse_args(argv)
            generated = m.commands(args)
            self.assertTrue(generated)
            if args.action == 'infer-benchmark':
                self.assertEqual([c[2] for c in generated], ['evaluate', 'benchmark'])
                self.assertEqual(generated[-1][-4:], ['--warmup', '50', '--frames', '500'])

    def module(self):
        spec = importlib.util.spec_from_file_location('experiment', Path(__file__).resolve().parents[1] / 'experiment.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_english_sample_paths_gpu_at_end_and_separate_smoke(self):
        m = self.module()
        args = m.parser().parse_args(['smoke', 'phase0_sample2', '--run', 'smoke001', '--gpu', '3'])
        commands = m.commands(args)
        self.assertEqual(args.gpu, 3)
        self.assertIn('--steps', commands[1])
        self.assertIn('20', commands[1])
        self.assertIn('/data/jch/outputs/efficientad/phase0_sample2/small/smoke001', commands[1])
        self.assertTrue(all('--allow-no-penalty' not in c for c in commands))
        args.action = 'train'
        self.assertNotIn('--steps', m.commands(args)[1])
        with self.assertRaises(SystemExit):
            m.parser().parse_args(['train', 'phase0_sample1', '--run', '../bad', '--gpu', '0'])

    def test_phase1_samples_use_phase1_data_root(self):
        m = self.module()
        for sample in ['phase1_sample1', 'phase1_sample2', 'phase1_sample3', 'phase1_sample4']:
            args = m.parser().parse_args(['preflight', sample, '--gpu', '2'])
            generated = m.commands(args)
            check = generated[0]
            self.assertIn('/data/jch/datasets/braid_defect/phase1', check)
            self.assertIn(f'/data/jch/datasets/braid_defect/efficientad/{sample}/manifest.json', check)

    def test_phase1_documented_experiment_commands_parse_and_end_with_gpu(self):
        m = self.module()
        text = (Path(__file__).resolve().parents[1] / 'docs/phase1-experiment-commands.md').read_text(encoding='utf-8')
        lines = [line for line in text.splitlines() if line.startswith('bash scripts/phase1.sh ')]
        self.assertGreaterEqual(len(lines), 40)
        for line in lines:
            argv = shlex.split(line)[2:]
            self.assertEqual(argv[-2:], ['--gpu', '0'])
            self.assertTrue(argv[1].startswith('phase1_sample'))
            self.assertTrue(m.commands(m.parser().parse_args(argv)))

    def test_failure_prints_physical_gpu_and_stops_pipeline(self):
        m = self.module()
        output = io.StringIO()
        with patch.object(m, 'resolve_gpu', return_value=('GPU-test', 'RTX 3090')), \
             patch.object(m.subprocess, 'run', side_effect=m.subprocess.CalledProcessError(7, 'check')) as run, \
             redirect_stdout(output):
            code = m.main(['train', 'phase0_sample1', '--gpu', '4'])
        self.assertEqual(code, 7)
        self.assertEqual(run.call_count, 1)
        self.assertIn('physical_gpu=4', output.getvalue().splitlines()[-1])
        self.assertIn('exit_code=7', output.getvalue().splitlines()[-1])
        self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], 'GPU-test')

