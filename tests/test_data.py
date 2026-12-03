import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


class DataTests(unittest.TestCase):
    def test_tiles_cover_edges_and_small_images(self):
        from braid.data import tile_boxes, assemble_maps
        boxes = tile_boxes(1100, 300, 512, 384)
        self.assertEqual(boxes, [(0, 0, 512, 300), (384, 0, 896, 300), (588, 0, 1100, 300)])
        merged = assemble_maps([np.ones((5, 5)) * 7 for _ in boxes], boxes, 1100, 300)
        np.testing.assert_allclose(merged, 7)
        self.assertEqual(tile_boxes(30, 20, 512, 384), [(0, 0, 30, 20)])
        with self.assertRaises(ValueError):
            tile_boxes(1000, 200, 256, 300)

    def test_assembly_rejects_uncovered_pixels(self):
        from braid.data import assemble_maps
        with self.assertRaises(ValueError):
            assemble_maps([np.ones((2, 2))], [(0, 0, 2, 2)], 3, 2)

    def test_split_is_disjoint_and_keeps_groups(self):
        from braid.data import split_normals
        rows = [{'source': f'{i:02d}.png', 'group': str(i // 2)} for i in range(20)]
        result = split_normals(rows, [.7, .15, .15])
        self.assertEqual(result, split_normals(rows, [.7, .15, .15]))
        partitions = [{r['group'] for r in result[s]} for s in ['train', 'calibration', 'test']]
        self.assertTrue(all(partitions))
        self.assertFalse(partitions[0] & partitions[1] or partitions[0] & partitions[2] or partitions[1] & partitions[2])
        self.assertEqual(sum(map(len, result.values())), 20)
        with self.assertRaises(ValueError):
            split_normals([{'source': 'x', 'group': 'one'}], [.7, .15, .15])

    def test_prepare_no_leakage_relocation_and_duplicate_rejection(self):
        from braid.data import prepare, load_manifest, manifest_digest
        from braid.config import load_config
        cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/dataset1_small.json')
        cfg.update(normal_dir='ok', anomaly_dir='ng')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'ok').mkdir()
            (root / 'ng').mkdir()
            for i in range(12):
                a = np.random.default_rng(i).integers(0, 255, (64, 80, 3), dtype=np.uint8)
                Image.fromarray(a).save(root / 'ok' / f'{i:02d}.png')
            Image.new('RGB', (80, 64), 'red').save(root / 'ng/bad.png')
            out = root / 'work'
            manifest = prepare(cfg, root, out)
            train = [r for r in manifest['records'] if r['split'] == 'train']
            self.assertTrue(all(r['label'] == 0 for r in train))
            self.assertEqual(set(manifest['roi_fit_sources']), {r['source'] for r in train})
            loaded = load_manifest(out / 'manifest.json', root)
            self.assertEqual(manifest_digest(manifest), manifest_digest(loaded))
            self.assertEqual(sum(r['label'] == 1 for r in manifest['records']), 1)
            with self.assertRaises(FileExistsError):
                prepare(cfg, root, out)
            (root / 'groups.json').write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'group'):
                prepare({**cfg, 'groups_file': 'groups.json'}, root, root / 'grouped')
            (root / 'ng/copy.png').write_bytes((root / 'ok/00.png').read_bytes())
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                prepare(cfg, root, root / 'other')

    def test_auxiliary_overlap_reencoding_and_same_count_replacement(self):
        from braid.data import penalty_inventory, sha256_file
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB', (8, 8), 'red').save(root / 'heldout.png')
            m = {'data_root': str(root), 'records': [{'source': 'heldout.png', 'sha256': sha256_file(root / 'heldout.png')}]}
            auxiliary = root / 'auxiliary'
            auxiliary.mkdir()
            Image.new('RGB', (8, 8), 'red').save(auxiliary / 'reencoded.bmp')
            with self.assertRaisesRegex(ValueError, 'overlap'):
                penalty_inventory(auxiliary, m)
            Image.new('RGB', (8, 8), 'green').save(auxiliary / 'reencoded.bmp')
            first = penalty_inventory(auxiliary, m)
            Image.new('RGB', (8, 8), 'blue').save(auxiliary / 'reencoded.bmp')
            second = penalty_inventory(auxiliary, m)
            self.assertEqual(first['count'], second['count'])
            self.assertNotEqual(first['sha256'], second['sha256'])

    def test_invalid_config_and_score(self):
        from braid.config import load_config, validate_config
        from braid.metrics import image_score
        cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/dataset1_small.json')
        cfg['stride'] = cfg['tile_size'] + 1
        with self.assertRaises(ValueError):
            validate_config(cfg)
        self.assertEqual(image_score(np.array([[1, 2], [3, 10]]), .25), 10)
        self.assertEqual(image_score(np.array([[1, 2], [3, 10]]), .5), 6.5)
