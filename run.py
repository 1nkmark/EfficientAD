#!/usr/bin/env python3
"""Explicit command entry point. No network or training on import."""
import argparse
import importlib.util
import json
from pathlib import Path

from braid.config import load_config
from braid.data import boxes_for, load_manifest, manifest_digest, prepare, verify_sources, write_json

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Split original images; fit ROI from train normals only')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p = sub.add_parser('check', help='Validate configuration/resources without running a model')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--weights-dir', type=Path, default=ROOT/'weights')
    p.add_argument('--penalty-dir', type=Path)
    p.add_argument('--allow-no-penalty', action='store_true')
    p.add_argument('--code-only', action='store_true')
    p = sub.add_parser('download-weights', help='Explicitly download verified PDN teachers')
    p.add_argument('--weights-dir', type=Path, default=ROOT/'weights')
    p.add_argument('--model-size', choices=['small', 'medium', 'both'], default='both')
    p = sub.add_parser('train', help='Train on normals; calibrate without test-label access')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--weights-dir', type=Path, default=ROOT/'weights')
    p.add_argument('--penalty-dir', type=Path)
    p.add_argument('--allow-no-penalty', action='store_true')
    p.add_argument('--steps', type=int, help='Smoke/ablation override; full configuration is 70000')
    p.add_argument('--resume', type=Path)
    p.add_argument('--device', default='cuda')
    for command in ['evaluate', 'predict', 'benchmark']:
        p = sub.add_parser(command)
        p.add_argument('--manifest', type=Path, required=True)
        p.add_argument('--data-root', type=Path)
        p.add_argument('--checkpoint', type=Path, required=True)
        p.add_argument('--device', default='cuda')
        p.add_argument('--output', type=Path, required=True)
        if command == 'evaluate':
            p.add_argument('--save-maps', action='store_true')
        elif command == 'predict':
            p.add_argument('--image', type=Path, required=True)
        else:
            p.add_argument('--frames', type=int, default=500)
            p.add_argument('--warmup', type=int, default=50)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        m = prepare(load_config(args.config), args.data_root, args.work_dir)
        result = {'manifest': str(args.work_dir/'manifest.json'), 'manifest_sha256': manifest_digest(m),
                  'roi': m['roi'], 'image_size': m['image_size'], 'tiles_per_image': len(boxes_for(m)),
                  'counts': {f'{s}_{label}': sum(r['split'] == s and r['label'] == label for r in m['records'])
                             for s in ['train', 'calibration', 'test'] for label in [0, 1]},
                  'split_policy': m['split_policy']}
    elif args.command == 'check':
        c = load_config(args.config)
        result = {'configuration_valid': True, 'model_size': c['model_size'], 'missing': []}
        if not args.code_only:
            if importlib.util.find_spec('torch') is None:
                result['missing'].append('PyTorch runtime')
            if args.manifest is None:
                result['missing'].append('--manifest')
            else:
                from braid.data import PREPROCESS_KEYS
                m = load_manifest(args.manifest, args.data_root)
                verify_sources(m)
                for k in PREPROCESS_KEYS:
                    if c[k] != m['preprocess'][k]:
                        raise ValueError(f'Config/manifest mismatch: {k}')
                result['manifest_sha256'] = manifest_digest(m)
            from braid.weights import verify_weight
            try:
                result['teacher'] = verify_weight(args.weights_dir/f"teacher_{c['model_size']}.pth", c['model_size'])
            except FileNotFoundError:
                result['missing'].append('Verified PDN teacher checkpoint')
            if args.penalty_dir and args.allow_no_penalty:
                raise ValueError('Choose penalty data OR no-penalty ablation')
            if not args.allow_no_penalty:
                from braid.data import SUFFIXES
                if not args.penalty_dir or not any(p.is_file() and p.suffix.lower() in SUFFIXES for p in args.penalty_dir.rglob('*')):
                    result['missing'].append('Auxiliary penalty images or explicit --allow-no-penalty')
                elif args.manifest is not None:
                    from braid.data import penalty_inventory
                    result['penalty'] = penalty_inventory(args.penalty_dir, m)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result['missing'] else 0
    elif args.command == 'download-weights':
        from braid.weights import download_weights
        result = download_weights(args.weights_dir, ['small', 'medium'] if args.model_size == 'both' else [args.model_size])
    else:
        from braid.engine import Detector, benchmark, evaluate, save_visualization, train
        m = load_manifest(args.manifest, args.data_root, check_files=args.command != 'predict')
        if args.command == 'train':
            path = train(load_config(args.config), m, args.work_dir, args.weights_dir, args.penalty_dir,
                         args.device, args.allow_no_penalty, args.steps, args.resume)
            result = {'checkpoint': str(path)}
        else:
            detector = Detector(args.checkpoint, m, args.device)
            if args.command == 'evaluate':
                result = evaluate(detector, args.output, args.save_maps)
            elif args.command == 'benchmark':
                if args.output.exists():
                    raise FileExistsError(args.output)
                verify_sources(m)
                result = benchmark(detector, args.frames, args.warmup)
                write_json(args.output, result)
            else:
                import numpy as np
                args.output.mkdir(parents=True, exist_ok=False)
                row = {'source': str(args.image.resolve())}
                score, values = detector.predict(row)
                result = {'source': row['source'], 'score': score, 'threshold': detector.threshold,
                          'prediction': 'NG' if score >= detector.threshold else 'OK', 'roi': m['roi']}
                np.save(args.output/'map.npy', values)
                save_visualization(detector, row, values, args.output/'overlay.jpg')
                write_json(args.output/'prediction.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
