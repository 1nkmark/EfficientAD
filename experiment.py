"""Explicit phase commands. Importing or --help never starts an experiment."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA_ROOTS = {
    'phase0': '/data/jch/datasets/braid_defect/phase0',
    'phase1': '/data/jch/datasets/braid_defect/phase1',
}
MANIFESTS = '/data/jch/datasets/braid_defect/efficientad'
WEIGHTS = '/data/jch/models/efficientad'
PENALTY = '/data/jch/datasets/imagenette2/train'
OUTPUTS = '/data/jch/outputs/efficientad'
SAMPLES = [f'phase0_sample{i}' for i in range(1, 3)] + [f'phase1_sample{i}' for i in range(1, 5)]


def identifier(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise argparse.ArgumentTypeError('Use letters, digits, underscore or hyphen only')
    return value


def gpu_index(value):
    if not value.isdecimal():
        raise argparse.ArgumentTypeError('GPU must be a nonnegative physical index')
    return int(value)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['preflight', 'smoke', 'train', 'infer', 'benchmark', 'infer-benchmark'])
    p.add_argument('sample', choices=SAMPLES)
    p.add_argument('--model', choices=['small', 'medium'], default='small')
    p.add_argument('--run', type=identifier, default='exp001')
    p.add_argument('--report', type=identifier, default='report001')
    p.add_argument('--gpu', type=gpu_index, required=True, help='Physical nvidia-smi index; printed at exit')
    return p


def commands(args):
    base = [sys.executable, str(ROOT / 'run.py')]
    manifest = f'{MANIFESTS}/{args.sample}/manifest.json'
    config = str(ROOT / 'configs' / f'{args.sample}_{args.model}.json')
    work = f'{OUTPUTS}/{args.sample}/{args.model}/{args.run}'
    phase = args.sample.split('_', 1)[0]
    data_root = DATA_ROOTS[phase]
    resources = ['--config', config, '--manifest', manifest, '--data-root', data_root,
                 '--weights-dir', WEIGHTS, '--penalty-dir', PENALTY]
    check = base + ['check'] + resources
    inference = ['--manifest', manifest, '--data-root', data_root,
                 '--checkpoint', f'{work}/checkpoint.pt', '--device', 'cuda']
    evaluate = base + ['evaluate'] + inference + ['--output', f'{work}/{args.report}_evaluation', '--save-maps']
    benchmark = base + ['benchmark'] + inference + ['--output', f'{work}/{args.report}_benchmark.json',
                                                  '--warmup', '50', '--frames', '500']
    if args.action == 'preflight':
        return [check, [sys.executable, '-c',
                'import torch; print("torch=",torch.__version__,"cuda_runtime=",torch.version.cuda); '
                'assert torch.cuda.is_available(), "CUDA unavailable"; '
                'assert torch.cuda.device_count()==1, "Expected exactly one selected GPU"; '
                'print("visible_device=cuda:0", torch.cuda.get_device_name(0))']]
    if args.action in {'train', 'smoke'}:
        train = base + ['train'] + resources + ['--work-dir', work, '--device', 'cuda']
        if args.action == 'smoke':
            train += ['--steps', '20']
            benchmark[-3:] = ['2', '--frames', '5']
            return [check, train, evaluate, benchmark]
        return [check, train]
    return {'infer': [evaluate], 'benchmark': [benchmark], 'infer-benchmark': [evaluate, benchmark]}[args.action]


def resolve_gpu(index):
    result = subprocess.run(['nvidia-smi', f'--id={index}', '--query-gpu=uuid,name',
                             '--format=csv,noheader'], check=True, capture_output=True, text=True)
    lines = result.stdout.strip().splitlines()
    if len(lines) != 1:
        raise ValueError('Expected one physical GPU')
    uuid, name = [v.strip() for v in lines[0].split(',', 1)]
    if not uuid.startswith('GPU-'):
        raise ValueError('Invalid NVIDIA GPU UUID')
    return uuid, name


def main(argv=None):
    args = parser().parse_args(argv)
    code, uuid = 1, 'unresolved'
    try:
        uuid, name = resolve_gpu(args.gpu)
        print(f'[GPU] physical_gpu={args.gpu} uuid={uuid} name={name} visible_device=cuda:0', flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', PYTHONUTF8='1',
                   TMPDIR='/data/jch/tmp', TORCH_HOME='/data/jch/cache/torch',
                   XDG_CACHE_HOME='/data/jch/cache/xdg')
        env.pop('PYTHONPATH', None)
        for command in commands(args):
            subprocess.run(command, cwd=ROOT, env=env, check=True)
        code = 0
    except subprocess.CalledProcessError as error:
        code = error.returncode if error.returncode > 0 else 128-error.returncode
        print(f'Command failed: {error}', file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        code = 130
    except (OSError, ValueError) as error:
        print(f'Configuration error: {error}', file=sys.stderr, flush=True)
    finally:
        print(f'[END] sample={args.sample} action={args.action} physical_gpu={args.gpu} uuid={uuid} exit_code={code}', flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())

