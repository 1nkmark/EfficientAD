"""Standard EfficientAD losses with explicit braid data and evaluation protocols.

Architecture/loss reference: nelson1425/EfficientAD, Apache-2.0, pinned revision
fcab5146f84ae17597044ad5ddf1656ccf805401. This is a braid adaptation, not an
author-provided implementation or a claim of reproducing benchmark accuracy.
"""
import csv
import itertools
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import (PREPROCESS_KEYS, SUFFIXES, assemble_maps, boxes_for, manifest_digest,
                   network_tiles, penalty_inventory, read_roi, unpad_tile_map, verify_sources, write_json)
from .metrics import classification_metrics, image_score
from .networks import get_autoencoder, get_pdn_small, get_pdn_medium
from .weights import verify_weight

MEAN = np.array([.485, .456, .406], dtype=np.float32)[:, None, None]
STD = np.array([.229, .224, .225], dtype=np.float32)[:, None, None]


def to_tensor(image):
    array = np.asarray(image.convert('RGB'), dtype=np.float32).transpose(2, 0, 1) / 255
    return torch.from_numpy(((array - MEAN) / STD).copy())


def augmented(image):
    enhancer = random.choice([ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color])
    return enhancer(image).enhance(random.uniform(.8, 1.2))


class TileDataset(Dataset):
    def __init__(self, manifest, split='train'):
        self.manifest = manifest
        self.records = [r for r in manifest['records'] if r['split'] == split]
        self.boxes = boxes_for(manifest)
        if not self.records:
            raise ValueError(f'No records for {split}')

    def __len__(self):
        return len(self.records) * len(self.boxes)

    def __getitem__(self, index):
        record, box = self.records[index // len(self.boxes)], self.boxes[index % len(self.boxes)]
        image = next(network_tiles(read_roi(self.manifest, record), [box], self.manifest['preprocess']))
        return to_tensor(image), to_tensor(augmented(image))


class PenaltyDataset(Dataset):
    def __init__(self, directory, manifest):
        self.inventory = penalty_inventory(directory, manifest)
        self.paths = sorted(p for p in Path(directory).rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES)
        if not self.paths:
            raise ValueError(f'No auxiliary images in {directory}')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as raw:
            image = raw.convert('RGB').resize((512, 512), Image.Resampling.BILINEAR)
        if random.random() < .3:
            image = image.convert('L').convert('RGB')
        return to_tensor(image.crop((128, 128, 384, 384)))


class EfficientAD(nn.Module):
    def __init__(self, size):
        super().__init__()
        if size not in {'small', 'medium'}:
            raise ValueError('Unknown PDN size')
        build = get_pdn_small if size == 'small' else get_pdn_medium
        self.teacher = build(384).requires_grad_(False).eval()
        self.student = build(768)
        self.autoencoder = get_autoencoder(384)
        self.register_buffer('teacher_mean', torch.zeros(1, 384, 1, 1))
        self.register_buffer('teacher_std', torch.ones(1, 384, 1, 1))

    def normalized_teacher(self, x):
        with torch.no_grad():
            return (self.teacher(x) - self.teacher_mean) / self.teacher_std

    def forward(self, x):
        teacher, student, ae = self.normalized_teacher(x), self.student(x), self.autoencoder(x)
        return ((teacher-student[:, :384]).square().mean(1, keepdim=True),
                (ae-student[:, 384:]).square().mean(1, keepdim=True))


def training_loss(model, image_st, image_ae, penalty, hard_quantile):
    distance = (model.normalized_teacher(image_st)-model.student(image_st)[:, :384]).square()
    cutoff = torch.quantile(distance.detach(), hard_quantile)
    loss = distance[distance >= cutoff].mean()
    if penalty is not None:
        loss = loss + model.student(penalty)[:, :384].square().mean()
    ae = model.autoencoder(image_ae)
    loss = loss + (model.normalized_teacher(image_ae)-ae).square().mean()
    # Keep the reference implementation's gradient into both AE and student here.
    return loss + (ae-model.student(image_ae)[:, 384:]).square().mean()


@torch.no_grad()
def teacher_statistics(model, loader, device):
    sums = torch.zeros(384, dtype=torch.float64, device=device)
    squares = torch.zeros_like(sums)
    count = 0
    for images, _ in loader:
        features = model.teacher(images.to(device)).double()
        sums += features.sum((0, 2, 3))
        squares += features.square().sum((0, 2, 3))
        count += features.shape[0]*features.shape[2]*features.shape[3]
    mean = sums / count
    std = (squares / count - mean.square()).clamp_min(1e-12).sqrt()
    model.teacher_mean.copy_(mean.float()[None, :, None, None])
    model.teacher_std.copy_(std.float()[None, :, None, None])


def endless(loader):
    while True:
        yield from loader


def resolve_device(value):
    device = torch.device(value)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; check the server environment or pass --device cpu')
    return device


@torch.no_grad()
def raw_image_maps(model, manifest, record, device, batch_size):
    model.eval()
    image = read_roi(manifest, record)
    boxes = boxes_for(manifest)
    tensors = network_tiles(image, boxes, manifest['preprocess'])
    st_maps, ae_maps = [], []
    offset = 0
    while batch := list(itertools.islice(tensors, batch_size)):
        x = torch.stack([to_tensor(p) for p in batch]).to(device)
        st, ae = model(x)
        # Reference 56x56 map -> zero border -> 64x64 -> 256x256 input coordinates.
        for source, output in [(st, st_maps), (ae, ae_maps)]:
            values = F.interpolate(F.pad(source, (4, 4, 4, 4)), size=(256, 256),
                                   mode='bilinear', align_corners=False)[:, 0].cpu().numpy()
            for i, value in enumerate(values):
                output.append(unpad_tile_map(value, boxes[offset+i], manifest['preprocess']))
        offset += len(batch)
    return (assemble_maps(st_maps, boxes, image.width, image.height),
            assemble_maps(ae_maps, boxes, image.width, image.height))


def map_quantiles(maps):
    # Bounded deterministic sampling per original image, independent of labels.
    samples = [np.asarray(m).ravel()[::max(1, math.ceil(np.asarray(m).size / 100000))] for m in maps]
    values = np.concatenate(samples)
    start, end = np.quantile(values, [.9, .995])
    if not np.isfinite(values).all() or end-start <= 1e-12:
        raise ValueError('Constant/nonfinite calibration maps; inspect images and teacher statistics')
    return [float(start), float(end)]


def combined_map(st, ae, calibration):
    s0, s1 = calibration['st_quantiles']
    a0, a1 = calibration['ae_quantiles']
    return .5 * (.1*(st-s0)/(s1-s0)) + .5 * (.1*(ae-a0)/(a1-a0))


def calibrate(model, manifest, config, device):
    rows = [r for r in manifest['records'] if r['split'] == 'calibration']
    pairs = [raw_image_maps(model, manifest, row, device, config['inference_batch_size']) for row in rows]
    calibration = {'st_quantiles': map_quantiles([p[0] for p in pairs]),
                   'ae_quantiles': map_quantiles([p[1] for p in pairs])}
    scores = [image_score(combined_map(*p, calibration), config['score_fraction']) for p in pairs]
    calibration.update(threshold=float(np.quantile(scores, config['threshold_quantile'])),
                       threshold_quantile=config['threshold_quantile'], normal_images=len(rows),
                       normal_scores=scores)
    return calibration


def save_checkpoint(path, payload):
    temporary = Path(str(path) + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def train(config, manifest, work_dir, weights_dir, penalty_dir, device_name,
          allow_no_penalty=False, steps=None, resume=None):
    for key in PREPROCESS_KEYS:
        if config[key] != manifest['preprocess'][key]:
            raise ValueError(f'Config differs from prepared manifest: {key}')
    verify_sources(manifest)
    if penalty_dir is None and not allow_no_penalty:
        raise ValueError('Provide --penalty-dir or explicitly select --allow-no-penalty ablation')
    if penalty_dir is not None and allow_no_penalty:
        raise ValueError('Choose penalty data OR explicit no-penalty ablation')
    device = resolve_device(device_name)
    total_steps = config['train_steps'] if steps is None else steps
    if total_steps < 1:
        raise ValueError('steps must be positive')
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    final = work / 'checkpoint.pt'
    last = work / 'checkpoint.last.pt'
    if final.exists() or (last.exists() and resume is None):
        raise FileExistsError('Existing training output; use a new work directory or --resume checkpoint.last.pt')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cudnn.benchmark = False
    teacher_path = Path(weights_dir) / f"teacher_{config['model_size']}.pth"
    teacher_metadata = verify_weight(teacher_path, config['model_size'])
    model = EfficientAD(config['model_size']).to(device)
    model.teacher.load_state_dict(torch.load(teacher_path, map_location='cpu', weights_only=True), strict=True)
    training_set = TileDataset(manifest)
    loader = DataLoader(training_set, batch_size=1, shuffle=True, num_workers=config['num_workers'])
    optimizer = torch.optim.Adam(itertools.chain(model.student.parameters(), model.autoencoder.parameters()),
                                 lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, int(.95*total_steps)), gamma=.1)
    identity = manifest_digest(manifest)
    start = 0
    penalty_set = PenaltyDataset(penalty_dir, manifest) if penalty_dir else None
    metadata = {'schema': 1, 'config': config, 'manifest_sha256': identity, 'teacher': teacher_metadata,
                'total_steps': total_steps, 'penalty_enabled': penalty_set is not None,
                'penalty_images': len(penalty_set) if penalty_set else 0,
                'penalty_sha256': penalty_set.inventory['sha256'] if penalty_set else None,
                'torch_version': str(torch.__version__), 'device': str(device)}
    if resume:
        old = torch.load(resume, map_location='cpu', weights_only=True)
        for key in ['config', 'manifest_sha256', 'total_steps', 'penalty_enabled', 'penalty_images', 'penalty_sha256']:
            if old.get(key) != metadata[key]:
                raise ValueError(f'Resume metadata mismatch: {key}')
        model.load_state_dict(old['state_dict'])
        optimizer.load_state_dict(old['optimizer'])
        scheduler.load_state_dict(old['scheduler'])
        start = old['step']
        random.setstate(old['python_rng'])
        torch.set_rng_state(old['torch_rng'])
        if device.type == 'cuda' and old.get('cuda_rng'):
            torch.cuda.set_rng_state_all(old['cuda_rng'])
    else:
        teacher_statistics(model, DataLoader(training_set, batch_size=1, shuffle=False), device)
    iterator = endless(loader)
    penalty_iterator = endless(DataLoader(penalty_set, batch_size=1, shuffle=True)) if penalty_set else itertools.repeat(None)
    log_path = work / 'training.jsonl'
    with log_path.open('a', encoding='utf-8') as log:
        for step in range(start, total_steps):
            model.student.train()
            model.autoencoder.train()
            model.teacher.eval()
            image_st, image_ae = next(iterator)
            penalty = next(penalty_iterator)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, image_st.to(device), image_ae.to(device),
                                 penalty.to(device) if penalty is not None else None, config['hard_quantile'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at step {step+1}')
            loss.backward()
            optimizer.step()
            scheduler.step()
            if (step+1) % 100 == 0 or step == start or step+1 == total_steps:
                import json
                line = {'step': step+1, 'loss': loss.item(), 'lr': optimizer.param_groups[0]['lr']}
                log.write(json.dumps(line)+'\n')
                log.flush()
                print(line, flush=True)
            if (step+1) % 1000 == 0 or step+1 == total_steps:
                save_checkpoint(last, {**metadata, 'state_dict': model.state_dict(), 'step': step+1,
                                       'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                                       'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state(),
                                       'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []})
    calibration = calibrate(model, manifest, config, device)
    save_checkpoint(final, {**metadata, 'state_dict': model.state_dict(), 'step': total_steps, 'calibration': calibration})
    write_json(work / 'training_summary.json', {**metadata, 'calibration': calibration,
               'checkpoint': final.name, 'note': 'No test images are used during optimization/calibration.'})
    return final


class Detector:
    def __init__(self, checkpoint, manifest, device_name):
        self.device = resolve_device(device_name)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if payload.get('schema') != 1 or 'calibration' not in payload:
            raise ValueError('Expected a final calibrated checkpoint.pt')
        if payload['manifest_sha256'] != manifest_digest(manifest):
            raise ValueError('Checkpoint/manifest mismatch; use the exact preparation manifest')
        self.config, self.manifest = payload['config'], manifest
        self.calibration = payload['calibration']
        self.threshold = self.calibration['threshold']
        self.model = EfficientAD(self.config['model_size']).to(self.device)
        self.model.load_state_dict(payload['state_dict'], strict=True)
        self.model.eval()
        self.checkpoint = str(Path(checkpoint).resolve())

    def predict(self, record):
        st, ae = raw_image_maps(self.model, self.manifest, record, self.device, self.config['inference_batch_size'])
        values = combined_map(st, ae, self.calibration)
        return image_score(values, self.config['score_fraction']), values


def save_visualization(detector, record, values, destination):
    # Shared color scale determined by calibration, never by test-set extrema.
    scale = max(abs(detector.threshold), .1)
    normalized = np.clip(values / scale, 0, 1)
    colors = np.stack([255*normalized, 80*(1-normalized), 255*(1-normalized)], axis=-1).astype(np.uint8)
    roi = read_roi(detector.manifest, record)
    overlay = Image.blend(roi, Image.fromarray(colors), .5)
    canvas = Image.new('RGB', (roi.width*2, roi.height))
    canvas.paste(roi, (0, 0))
    canvas.paste(overlay, (roi.width, 0))
    canvas.thumbnail((1600, 1600))
    canvas.save(destination)


def evaluate(detector, output_dir, save_maps=False):
    verify_sources(detector.manifest)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for i, row in enumerate(r for r in detector.manifest['records'] if r['split'] == 'test'):
        score, values = detector.predict(row)
        result = {'source': row['source'], 'label': row['label'], 'score': score,
                  'prediction': int(score >= detector.threshold), 'threshold': detector.threshold}
        results.append(result)
        if save_maps:
            np.save(out / f'{i:04d}_map.npy', values)
            save_visualization(detector, row, values, out / f'{i:04d}_overlay.jpg')
    with (out / 'image_scores.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = classification_metrics([r['label'] for r in results], [r['score'] for r in results], detector.threshold)
    summary.update(normal_test_images=sum(r['label'] == 0 for r in results),
                   anomaly_test_images=sum(r['label'] == 1 for r in results),
                   checkpoint=detector.checkpoint, manifest_sha256=manifest_digest(detector.manifest),
                   config=detector.config, calibration=detector.calibration,
                   split_policy=detector.manifest['split_policy'])
    write_json(out / 'summary.json', summary)
    return summary


def benchmark(detector, frames=500, warmup=50):
    if frames < 1 or warmup < 0:
        raise ValueError('Invalid frame/warmup count')
    rows = [r for r in detector.manifest['records'] if r['split'] == 'test']
    elapsed = []
    for i in range(warmup+frames):
        if detector.device.type == 'cuda':
            torch.cuda.synchronize(detector.device)
        start = time.perf_counter()
        detector.predict(rows[i % len(rows)])
        if detector.device.type == 'cuda':
            torch.cuda.synchronize(detector.device)
        duration = (time.perf_counter()-start)*1000
        if i >= warmup:
            elapsed.append(duration)
    mean = float(np.mean(elapsed))
    return {'frames': frames, 'warmup': warmup, 'mean_ms': mean, 'p50_ms': float(np.percentile(elapsed, 50)),
            'p95_ms': float(np.percentile(elapsed, 95)), 'p99_ms': float(np.percentile(elapsed, 99)),
            'mean_fps': 1000/mean, 'tiles_per_image': len(boxes_for(detector.manifest)),
            'device': str(detector.device), 'checkpoint': detector.checkpoint,
            'torch_version': str(torch.__version__), 'config': detector.config,
            'scope': 'One original image: decode, ROI, all tiles, model, CPU reconstruction and scoring. Excludes model loading, file output, camera and PLC.'}
