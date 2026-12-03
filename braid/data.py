"""Prepare immutable image partitions and train-only ROI geometry."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
PREPROCESS_KEYS = ('dataset', 'mode', 'tile_size', 'stride', 'input_size', 'score_fraction')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def sha256_file(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def split_normals(rows, ratios):
    groups = {}
    for row in sorted(rows, key=lambda r: r['source']):
        groups.setdefault(row.get('group', row['source']), []).append(row)
    keys = list(groups)
    if len(keys) < 3:
        raise ValueError('At least three independent normal groups are required')
    # Contiguous groups: avoid interleaving adjacent frames across partitions.
    n_train = min(len(keys) - 2, max(1, int(len(keys) * ratios[0])))
    n_cal = min(len(keys) - n_train - 1, max(1, int(len(keys) * ratios[1])))
    sections = [keys[:n_train], keys[n_train:n_train+n_cal], keys[n_train+n_cal:]]
    return {name: [r for key in section for r in groups[key]]
            for name, section in zip(['train', 'calibration', 'test'], sections)}


def tile_boxes(width, height, tile_size, stride):
    if min(width, height, tile_size, stride) < 1 or stride > tile_size:
        raise ValueError('Invalid tile geometry or uncovered stride')
    def positions(length):
        end = max(0, length - tile_size)
        return sorted(set(list(range(0, end + 1, stride)) + [end]))
    return [(x, y, min(x+tile_size, width), min(y+tile_size, height))
            for y in positions(height) for x in positions(width)]


def boxes_for(manifest):
    x0, y0, x1, y1 = manifest['roi']
    c = manifest['preprocess']
    w, h = x1-x0, y1-y0
    return [(0, 0, w, h)] if c['mode'] == 'resize' else tile_boxes(w, h, c['tile_size'], c['stride'])


def assemble_maps(maps, boxes, width, height):
    if len(maps) != len(boxes) or not boxes:
        raise ValueError('Map/box count mismatch')
    total, count = np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
    for values, (x0, y0, x1, y1) in zip(maps, boxes):
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError('Tile outside image')
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError('Invalid anomaly map')
        resized = np.asarray(Image.fromarray(values).resize((x1-x0, y1-y0), Image.Resampling.BILINEAR))
        total[y0:y1, x0:x1] += resized
        count[y0:y1, x0:x1] += 1
    if np.any(count == 0):
        raise ValueError('Uncovered pixels in reconstruction')
    return total / count


def estimate_roi(paths, margin):
    profiles = []
    reference = None
    for path in paths:
        with Image.open(path) as image:
            reference = reference or image.size
            if image.size != reference:
                raise ValueError('Training image sizes differ; separate acquisition setups')
            w, h = image.size
            small = np.asarray(image.convert('L').resize((512, max(1, round(h*512/w)))), dtype=np.float32)
        profile = small.std(axis=1) + np.abs(np.diff(small, axis=1)).mean(axis=1)
        profiles.append(np.interp(np.linspace(0, 1, h), np.linspace(0, 1, len(profile)), profile))
    profile = np.median(profiles, axis=0)
    radius = max(1, round(reference[1] * .005))
    profile = np.convolve(np.pad(profile, (radius, radius), mode='edge'), np.ones(2*radius+1)/(2*radius+1), mode='valid')
    median = np.median(profile)
    threshold = max(median + 2 * np.median(np.abs(profile-median)), np.percentile(profile, 45))
    active = np.flatnonzero(profile > threshold)
    w, h = reference
    if len(active) < h * .03:
        # Preserve all pixels when a reliable foreground range cannot be inferred.
        return [0, 0, w, h], reference
    border = max(1, round(h*margin))
    return [0, max(0, int(active[0])-border), w, min(h, int(active[-1])+1+border)], reference


def prepare(config, data_root, work_dir):
    root, work = Path(data_root).resolve(), Path(work_dir).resolve()
    output = work / 'manifest.json'
    if output.exists():
        raise FileExistsError(f'Manifest already exists: {output}; use a new work directory')
    records, seen = [], {}
    groups = {}
    has_groups = config.get('groups_file') is not None
    if has_groups:
        if not config['groups_file']:
            raise ValueError('Empty groups_file path')
        groups = json.loads((root / config['groups_file']).read_text(encoding='utf-8-sig'))
        if not isinstance(groups, dict):
            raise ValueError('Expected group assignments as a JSON object')
    sizes = set()
    for directory, label in [(config['normal_dir'], 0), (config['anomaly_dir'], 1)]:
        paths = sorted(p for p in (root/directory).rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES)
        if not paths:
            raise ValueError(f'No images in {root/directory}')
        for path in paths:
            source = path.relative_to(root).as_posix()
            digest = sha256_file(path)
            with Image.open(path) as image:
                rgb = image.convert('RGB')
                sizes.add(rgb.size)
                pixel_hash = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            if pixel_hash in seen:
                raise ValueError(f'Duplicate image content: {source} and {seen[pixel_hash]}')
            seen[pixel_hash] = source
            if has_groups and label == 0 and source not in groups:
                raise ValueError(f'Missing group assignment: {source}')
            records.append({'source': source, 'sha256': digest, 'label': label,
                            'group': str(groups.get(source, source))})
    if len(sizes) != 1:
        raise ValueError('Mixed image sizes; configure separate datasets')
    split = split_normals([r for r in records if r['label'] == 0], config['split_ratios'])
    rows = [{**r, 'split': key} for key, items in split.items() for r in items]
    rows += [{**r, 'split': 'test'} for r in records if r['label'] == 1]
    roi, size = estimate_roi([root/r['source'] for r in split['train']], config['roi_margin'])
    manifest = {'version': 1, 'data_root': str(root), 'image_size': list(size), 'roi': roi,
                'preprocess': {k: config[k] for k in PREPROCESS_KEYS},
                'split_policy': 'contiguous_groups' if has_groups else 'contiguous_filenames_not_independent_batches',
                'roi_fit_sources': [r['source'] for r in split['train']], 'records': rows}
    work.mkdir(parents=True, exist_ok=True)
    write_json(output, manifest)
    # Visible ROI diagnostic from a training normal; never a test image.
    from PIL import ImageDraw
    with Image.open(root / split['train'][0]['source']) as raw:
        preview = raw.convert('RGB')
        ImageDraw.Draw(preview).rectangle(roi, outline='red', width=8)
        preview.thumbnail((1200, 1200))
        preview.save(work / 'roi_preview.jpg')
    return manifest


def manifest_digest(manifest):
    stable = {k: v for k, v in manifest.items() if k != 'data_root'}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_manifest(path, data_root=None, check_files=True):
    m = json.loads(Path(path).read_text(encoding='utf-8'))
    if m.get('version') != 1:
        raise ValueError('Unsupported manifest version')
    if data_root is not None:
        m['data_root'] = str(Path(data_root).resolve())
    root = Path(m['data_root']).resolve()
    seen, groups = set(), {}
    for r in m['records']:
        source = Path(r['source'])
        if source.is_absolute() or '..' in source.parts or r['source'] in seen:
            raise ValueError('Duplicate/unsafe manifest source')
        seen.add(r['source'])
        if r['split'] not in {'train', 'calibration', 'test'} or r['label'] not in {0, 1}:
            raise ValueError('Invalid label/split')
        if r['label'] == 1 and r['split'] != 'test':
            raise ValueError('Anomaly leakage into training/calibration')
        if r['label'] == 0:
            old = groups.setdefault(r['group'], r['split'])
            if old != r['split']:
                raise ValueError('Group crosses partitions')
        if check_files and not (root/source).is_file():
            raise FileNotFoundError(root/source)
    for split in ['train', 'calibration', 'test']:
        if not any(r['split'] == split and r['label'] == 0 for r in m['records']):
            raise ValueError(f'No normal images in {split}')
    return m


def verify_sources(manifest):
    for r in manifest['records']:
        if sha256_file(Path(manifest['data_root']) / r['source']) != r['sha256']:
            raise ValueError(f"Source changed since preparation: {r['source']}")


def penalty_inventory(directory, manifest):
    """Reject experiment overlap and identify the exact auxiliary image collection."""
    directory = Path(directory).resolve()
    paths = sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not paths:
        raise ValueError(f'No auxiliary images in {directory}')

    def pixels(path):
        with Image.open(path) as raw:
            rgb = raw.convert('RGB')
            return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()

    root = Path(manifest['data_root'])
    experiment_paths = {(root / r['source']).resolve() for r in manifest['records']}
    experiment_hashes = {r['sha256'] for r in manifest['records']}
    experiment_pixels = {pixels(path) for path in experiment_paths}
    inventory = []
    for path in paths:
        digest = sha256_file(path)
        if (path.resolve() in experiment_paths or digest in experiment_hashes
                or pixels(path) in experiment_pixels):
            raise ValueError(f'Auxiliary data overlap with experiment images: {path}')
        inventory.append([path.relative_to(directory).as_posix(), digest])
    identity = hashlib.sha256(json.dumps(inventory, ensure_ascii=False).encode()).hexdigest()
    return {'count': len(inventory), 'sha256': identity}


def read_roi(manifest, record):
    with Image.open(Path(manifest['data_root']) / record['source']) as raw:
        if list(raw.size) != manifest['image_size']:
            raise ValueError('Image dimensions differ from prepared acquisition setup')
        return raw.convert('RGB').crop(manifest['roi'])


def network_tiles(image, boxes, config):
    for box in boxes:
        patch = image.crop(box)
        if config['mode'] == 'tiles':
            # Edge replication: small ROIs are not stretched to fill a square.
            array = np.asarray(patch)
            size = config['tile_size']
            array = np.pad(array, ((0, size-array.shape[0]), (0, size-array.shape[1]), (0, 0)), mode='edge')
            patch = Image.fromarray(array)
        yield patch.resize((256, 256), Image.Resampling.BILINEAR)


def unpad_tile_map(values, box, config):
    if config['mode'] == 'resize':
        return values
    size = config['tile_size']
    full = np.asarray(Image.fromarray(np.asarray(values, np.float32)).resize((size, size), Image.Resampling.BILINEAR))
    return full[:box[3]-box[1], :box[2]-box[0]]
