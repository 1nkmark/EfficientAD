"""Explicit downloads, pinned to the attributed upstream Git revision."""
import hashlib
import urllib.request
from pathlib import Path

REVISION = 'fcab5146f84ae17597044ad5ddf1656ccf805401'
WEIGHTS = {
    'small': (10779715, '631c66c9efa7f1c0629bba344e8583fed9380bf0'),
    'medium': (32110923, '29db5c54b462ef32eec8ac1046b4a9770ac1dcb5'),
}


def verify_weight(path, size):
    path = Path(path)
    expected_size, expected_blob = WEIGHTS[size]
    if not path.is_file():
        raise FileNotFoundError(f'{path}: run download-weights before training')
    data = path.read_bytes()
    blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    if len(data) != expected_size or blob != expected_blob:
        raise ValueError(f'Teacher checkpoint does not match pinned upstream {size}: {path}')
    return {'filename': path.name, 'upstream_commit': REVISION,
            'git_blob_sha1': blob, 'sha256': hashlib.sha256(data).hexdigest()}


def download_weights(directory, sizes=('small', 'medium')):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for size in sizes:
        if size not in WEIGHTS:
            raise ValueError(f'Unknown model size: {size}')
        path = directory / f'teacher_{size}.pth'
        if not path.exists():
            url = f'https://raw.githubusercontent.com/nelson1425/EfficientAD/{REVISION}/models/{path.name}'
            temporary = path.with_suffix('.part')
            try:
                with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as output:
                    while block := response.read(1024 * 1024):
                        output.write(block)
                verify_weight(temporary, size)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        result[size] = verify_weight(path, size)
    return result
