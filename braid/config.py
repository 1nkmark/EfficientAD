"""JSON configuration; importing this module does not require PyTorch."""
import json
import math
from pathlib import Path


def load_config(path):
    path = Path(path).resolve()
    def read(current, seen):
        if current in seen:
            raise ValueError('Circular config inheritance')
        data = json.loads(current.read_text(encoding='utf-8-sig'))
        parent = data.pop('extends', None)
        base = read((current.parent / parent).resolve(), seen | {current}) if parent else {}
        return {**base, **data}
    config = read(path, set())
    validate_config(config)
    return config


def validate_config(c):
    required = {'dataset', 'normal_dir', 'anomaly_dir', 'model_size', 'input_size',
                'mode', 'tile_size', 'stride', 'split_ratios', 'seed', 'train_steps',
                'learning_rate', 'weight_decay', 'hard_quantile', 'score_fraction',
                'threshold_quantile', 'inference_batch_size', 'num_workers', 'roi_margin'}
    if required - c.keys():
        raise ValueError(f'Missing config keys: {sorted(required - c.keys())}')
    if c['model_size'] not in {'small', 'medium'} or c['input_size'] != 256:
        raise ValueError('Standard EfficientAD requires small/medium and input_size=256')
    if c['mode'] not in {'tiles', 'resize'}:
        raise ValueError('mode must be tiles or resize')
    for key in ['tile_size', 'stride', 'train_steps', 'inference_batch_size']:
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if c['stride'] > c['tile_size']:
        raise ValueError('stride cannot exceed tile_size: this leaves gaps')
    ratios = c['split_ratios']
    if len(ratios) != 3 or any(not 0 < v < 1 for v in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError('split_ratios must be three positive fractions summing to 1')
    for key in ['hard_quantile', 'score_fraction', 'threshold_quantile']:
        if not 0 < c[key] <= 1:
            raise ValueError(f'{key} must be in (0, 1]')
    if not 0 <= c['roi_margin'] < .5 or c['num_workers'] < 0:
        raise ValueError('Invalid ROI margin or worker count')
    if not math.isfinite(c['learning_rate']) or c['learning_rate'] <= 0:
        raise ValueError('learning_rate must be finite and positive')
    if not math.isfinite(c['weight_decay']) or c['weight_decay'] < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    for key in ['normal_dir', 'anomaly_dir']:
        p = Path(c[key])
        if p.is_absolute() or '..' in p.parts:
            raise ValueError(f'{key} must be relative to data_root')
