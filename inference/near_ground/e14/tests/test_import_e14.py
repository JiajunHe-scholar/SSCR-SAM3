"""Critical E14 import tests; generated fixtures are never reported as SAM3 data."""
from pathlib import Path
import importlib.util
import io
import json
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/import_flood_data.py'
spec = importlib.util.spec_from_file_location('import_flood_data', SCRIPT)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def encoded_image(array, fmt='PNG'):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format=fmt)
    return stream.getvalue()


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='e14_import_test_')
        self.root = Path(self.tmp.name)
        self.water = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=np.uint8)
        self.photo = np.full((3, 4, 3), 100, dtype=np.uint8)

    def tearDown(self):
        self.tmp.cleanup()

    def make_zip(self, key='deepflood', *, mask=None, photo=None, extras=None, copies=1, name=None):
        if mask is None:
            mask = np.repeat(self.water[..., None], 3, axis=2) if key == 'deepflood' else self.water
        if photo is None:
            photo = self.photo
        path = self.root / (name or M.SPECS[key]['archive'])
        prefix = M.SPECS[key]['prefix']
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            for i in range(1, copies + 1):
                stem = f'Flood_{i}' if key == 'deepflood' else f'rosemontpeace2_20220930{i:06d}'
                z.writestr(f'{prefix}/image/{stem}.jpg', encoded_image(photo, 'JPEG'))
                z.writestr(f'{prefix}/mask/{stem}.png', encoded_image(mask))
            for member, data in extras or []:
                z.writestr(member, data)
        return path

    def prepare(self, path, key='deepflood', *, name='prepared', count=1, **kwargs):
        return M.prepare_import(self.root / name, dataset=key, **{key: path},
                                strict_release=False, expected_counts={key: count}, **kwargs)

    def test_both_source_encodings_preserve_water_and_source_bytes(self):
        deep = self.make_zip('deepflood')
        web = self.make_zip('webcoos')
        source_hashes = [M.file_hashes(p)['sha256'] for p in (deep, web)]
        result = M.prepare_import(self.root / 'prepared', deepflood=deep, webcoos=web,
                                  strict_release=False, expected_counts={'deepflood': 1, 'webcoos': 1})
        self.assertEqual(result['selected_images'], 2)
        manifest = json.loads((self.root / 'prepared/samples_used.json').read_text())
        for row in manifest['samples']:
            self.assertFalse(Path(row['image_path']).is_absolute())
            gt = np.asarray(Image.open(self.root / 'prepared' / row['gt_path']))
            np.testing.assert_array_equal(gt, self.water * 255)
            self.assertEqual(row['gt_water_pixels'], 3)
            self.assertEqual(row['source_water_fraction'], 0.25)
            self.assertEqual(row['original_size'], [4, 3])
            self.assertEqual(row['annotation_status'], 'confirmed')
        self.assertEqual(source_hashes, [M.file_hashes(p)['sha256'] for p in (deep, web)])

    def test_unexpected_255_encoding_stops_instead_of_empty_gt(self):
        path = self.make_zip(mask=np.repeat((self.water * 255)[..., None], 3, axis=2))
        with self.assertRaisesRegex(M.ImportProblem, 'unexpected values'):
            self.prepare(path)
        self.assertFalse((self.root / 'prepared/samples_used.json').exists())

    def test_divergent_rgb_channels_rejected(self):
        mask = np.repeat(self.water[..., None], 3, axis=2)
        mask[0, 0, 2] = 1
        with self.assertRaisesRegex(M.ImportProblem, 'channels differ'):
            self.prepare(self.make_zip(mask=mask))

    def test_empty_source_label_rejected(self):
        with self.assertRaisesRegex(M.ImportProblem, 'source GT is empty'):
            self.prepare(self.make_zip(mask=np.zeros((3, 4, 3), dtype=np.uint8)))

    def test_dimension_mismatch_rejected_without_resize(self):
        with self.assertRaisesRegex(M.ImportProblem, 'Dimension mismatch'):
            self.prepare(self.make_zip(photo=np.full((4, 4, 3), 100, dtype=np.uint8)))

    def test_missing_label_rejected(self):
        path = self.root / 'Deepflood.zip'
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr('Deepflood/image/Flood_1.jpg', encoded_image(self.photo, 'JPEG'))
        with self.assertRaisesRegex(M.ImportProblem, 'Incomplete image/label pairing'):
            self.prepare(path)

    def test_traversal_member_rejected(self):
        path = self.make_zip(extras=[('../escaped.txt', b'bad')])
        with self.assertRaisesRegex(M.ImportProblem, 'Unsafe ZIP member'):
            self.prepare(path)
        self.assertFalse((self.root / 'escaped.txt').exists())

    def test_duplicate_member_rejected(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            path = self.make_zip(extras=[('Deepflood/image/Flood_1.jpg', encoded_image(self.photo, 'JPEG'))])
        with self.assertRaisesRegex(M.ImportProblem, 'Duplicate ZIP member'):
            self.prepare(path)

    def test_duplicate_stem_in_different_extensions_rejected(self):
        path = self.make_zip(extras=[('Deepflood/image/Flood_1.jpeg', encoded_image(self.photo, 'JPEG'))])
        with self.assertRaisesRegex(M.ImportProblem, 'Duplicate image stem'):
            self.prepare(path)

    def test_all_expected_pairs_required(self):
        with self.assertRaisesRegex(M.ImportProblem, 'expected 2 complete pairs, found 1'):
            self.prepare(self.make_zip(), count=2)

    def test_distinct_download_candidates_need_explicit_selection(self):
        self.make_zip()
        self.make_zip(name='Deepflood (1).zip', photo=np.full((3, 4, 3), 180, dtype=np.uint8))
        with self.assertRaisesRegex(M.ImportProblem, 'Ambiguous deepflood archives'):
            M.discover_archives(dataset='deepflood', data_dir=self.root)

    def test_identical_download_copies_are_one_source(self):
        path = self.make_zip()
        (self.root / 'Deepflood (1).zip').write_bytes(path.read_bytes())
        selected, discovery = M.discover_archives(dataset='deepflood', data_dir=self.root)
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(discovery['datasets']['deepflood']['candidates']), 2)
        self.assertIn('identical_download_copies', discovery['datasets']['deepflood']['reason'])

    def test_validate_only_creates_no_inference_manifest(self):
        result = self.prepare(self.make_zip(), validate_only=True)
        self.assertEqual(result['status'], 'validated_only')
        self.assertEqual(result['validated_images'], 1)
        self.assertFalse((self.root / 'prepared/inputs').exists())
        self.assertFalse((self.root / 'prepared/samples_used.json').exists())

    def test_exact_duplicates_retained_and_recorded(self):
        path = self.make_zip(copies=2)
        with zipfile.ZipFile(path) as z:
            photo_data = z.read('Deepflood/image/Flood_1.jpg')
        _, digest = M.decode_photo(photo_data, 'fixture')
        prior = self.root / 'prior.json'
        prior.write_text(json.dumps({'samples': [{'sample_id': 'sazara_001', 'dataset_id': 'hydroshare_sazara_2024',
                                                  'decoded_sha256': digest}]}))
        result = self.prepare(path, count=2, sazara_manifest=prior)
        self.assertEqual(result['selected_images'], 2)
        dup = result['duplicate_audit']
        self.assertEqual(len(dup['within_new_data_duplicate_groups']), 1)
        self.assertEqual(len(dup['prior_sazara_exact_overlaps']), 2)
        self.assertEqual(dup['reference']['near_duplicate_check'].split(';')[0], 'not_performed')

    def test_official_identity_check_runs_before_inference(self):
        path = self.make_zip()
        with self.assertRaisesRegex(M.ImportProblem, 'do not match the verified official archive'):
            M.prepare_import(self.root / 'prepared', dataset='deepflood', deepflood=path)

    def test_cli_success_with_pinned_fixture_identity(self):
        path = self.make_zip()
        fake_spec = dict(M.SPECS['deepflood'], count=1, **{k: v for k, v in M.file_hashes(path).items() if k in {'bytes', 'md5'}})
        with mock.patch.dict(M.SPECS, {'deepflood': fake_spec}):
            code = M.main(['--dataset', 'deepflood', '--deepflood', str(path), '--output', str(self.root / 'prepared')])
        self.assertEqual(code, 0)
        self.assertTrue((self.root / 'prepared/samples_used.json').is_file())

    def test_cli_failure_has_diagnostic_and_no_manifest(self):
        path = self.make_zip()
        code = M.main(['--dataset', 'deepflood', '--deepflood', str(path), '--output', str(self.root / 'prepared')])
        self.assertEqual(code, 2)
        self.assertTrue((self.root / 'prepared_diagnostic.zip').is_file())
        self.assertFalse((self.root / 'prepared/samples_used.json').exists())
        self.assertFalse(json.loads((self.root / 'prepared/import_error.json').read_text())['model_executed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
