"""CPU fixtures exercise corrupt and cross-document cache rejection."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

from dflash_trace.dataset import iter_chunks, safe_path
from dflash_trace.records import SCHEMA, atomic_json, digest_file, normalize_record
from dflash_trace.test_records import Tokenizer
from dflash_trace.verify import verify_sample


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors'),
                     'requires CPU torch and safetensors')
class DatasetTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.record = normalize_record({'token_ids':[1,2,3], 'loss_mask':[0,1,1],
                                        'reasoning_mask':[0,0,0]}, Tokenizer())
        directory = self.root/self.record['storage_id']
        directory.mkdir()
        chunks = []
        for index, (start, end) in enumerate(((0,2), (2,3))):
            rows = end-start
            checks = sorted({0, rows-1})
            data = {
                'token_ids':torch.tensor(self.record['token_ids'][start:end], dtype=torch.int32),
                'target_hc':torch.zeros(rows, 1, 4, 2048, dtype=torch.bfloat16),
                'teacher_head_input':torch.zeros(rows, 2048, dtype=torch.bfloat16),
                'position_ids':torch.arange(start, end, dtype=torch.int64).unsqueeze(0),
                'loss_mask':torch.tensor(self.record['loss_mask'][start:end], dtype=torch.uint8),
                'reasoning_mask':torch.zeros(rows, dtype=torch.uint8),
                'attention_mask':torch.ones(rows, dtype=torch.uint8),
                'document_ids':torch.zeros(rows, dtype=torch.int32),
                'head_check_rows':torch.tensor(checks, dtype=torch.int64),
                'head_check_top_ids':torch.zeros(len(checks), dtype=torch.int64),
                'head_check_top_values':torch.zeros(len(checks), dtype=torch.float32),
            }
            path = directory/f'chunk-{index:06d}.safetensors'
            save_file(data, str(path), metadata={'schema':SCHEMA,'token_start':str(start),'token_end':str(end)})
            chunks.append({'file':str(path.relative_to(self.root)), 'start':start, 'end':end,
                           'position_axes':1, 'sha256':digest_file(path)})
        self.record.update(seq_len=3, position_origin=0, chunks=chunks,
                           head_roundtrip_check=[{'rank':rank, 'rows_checked':3, 'max_abs_logit_error':0.0}
                                                 for rank in range(2)])
        self.record['hc_boundary_checks'] = [
            {'rank':rank, 'checks':[
                {'rank':rank, 'block_id':1, 'chunk_start':chunk['start'], 'method':'combine',
                 'local_rows_checked':sorted({0, chunk['end']-chunk['start']-1}), 'max_abs_error':0.0}
                for chunk in chunks]}
            for rank in range(2)]
        self.item = {'storage_id':self.record['storage_id'], 'sample_id':self.record['sample_id'],
                     'tokens':3, 'split':'train', 'record':str((directory/'record.json').relative_to(self.root))}
        self.commit_record()
        self.manifest = {'schema':SCHEMA, 'state':'complete', 'tp':2, 'layer_ids':[1],
                         'samples':[self.item], 'total_tokens':3}
        self.commit_manifest()

    def commit_record(self):
        path = self.root/self.item['record']
        atomic_json(path, self.record)
        self.item['record_sha256'] = digest_file(path)

    def commit_manifest(self):
        atomic_json(self.root/'manifest.json', self.manifest)

    def alter_tensor(self, index, key, update):
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
        chunk = self.record['chunks'][index]
        path = self.root/chunk['file']
        with safe_open(str(path), framework='pt') as handle:
            metadata = handle.metadata()
        data = load_file(str(path))
        if update is None:
            del data[key]
        else:
            data[key] = update(data[key])
        save_file(data, str(path), metadata=metadata)
        chunk['sha256'] = digest_file(path)
        self.commit_record()
        self.commit_manifest()

    def test_full_verification_and_unshifted_reader(self):
        self.assertEqual(verify_sample(self.root, self.item, 1), (3,2))
        chunks = list(iter_chunks(self.root, split='train'))
        self.assertEqual([part[1] for part in chunks], [0,2])
        self.assertEqual(chunks[1][2]['token_ids'].tolist(), [3])
        self.assertEqual(chunks[1][2]['loss_mask'].tolist(), [1])
        self.assertEqual(chunks[1][2]['position_ids'].tolist(), [[2]])
        self.assertEqual(list(iter_chunks(self.root, split='validation')), [])

    def test_complete_manifest_required_and_duplicate_split_rejected_before_filter(self):
        self.manifest['state'] = 'failed'
        self.commit_manifest()
        with self.assertRaisesRegex(ValueError, 'not completed'):
            list(iter_chunks(self.root))
        self.assertEqual(verify_sample(self.root, self.item, 1), (3,2))  # Resume validation is permitted.
        self.manifest['state'] = 'complete'
        duplicate = dict(self.item, split='test')
        self.manifest['samples'].append(duplicate)
        self.manifest['total_tokens'] = 6
        self.commit_manifest()
        with self.assertRaisesRegex(ValueError, 'cross-split'):
            list(iter_chunks(self.root, split='train'))

    def test_checksum_checked_by_default_and_on_resume(self):
        (self.root/self.item['record']).write_text('{}')
        for read in (lambda:list(iter_chunks(self.root)), lambda:verify_sample(self.root, self.item, 1)):
            with self.assertRaisesRegex(ValueError, 'checksum'):
                read()

    def test_record_identity_recomputed_even_with_updated_checksum(self):
        self.record['token_ids'][0] = 4
        self.commit_record()
        self.commit_manifest()
        with self.assertRaisesRegex(ValueError, 'identity'):
            list(iter_chunks(self.root))

    def test_record_split_must_match_manifest(self):
        self.record['split'] = 'test'
        self.commit_record()
        self.commit_manifest()
        with self.assertRaisesRegex(ValueError, 'identity'):
            list(iter_chunks(self.root, split='train'))

    def test_masks_must_be_binary_and_full_length(self):
        self.record['reasoning_mask'] = [0,0,2]
        self.commit_record()
        with self.assertRaisesRegex(ValueError, 'binary'):
            verify_sample(self.root, self.item, 1)
        self.record['reasoning_mask'] = [0,0,0,0]
        self.commit_record()
        with self.assertRaisesRegex(ValueError, 'token-aligned'):
            verify_sample(self.root, self.item, 1)

    def test_chunk_reordering_rejected(self):
        self.record['chunks'].reverse()
        self.commit_record()
        with self.assertRaisesRegex(ValueError, 'reordered'):
            verify_sample(self.root, self.item, 1)

    def test_reset_positions_and_shifted_ids_rejected_without_hash_verification(self):
        self.alter_tensor(1, 'position_ids', lambda value:value*0)
        with self.assertRaisesRegex(ValueError, 'Position'):
            list(iter_chunks(self.root, verify_hashes=False))
        self.alter_tensor(1, 'position_ids', lambda value:value+2)
        self.alter_tensor(1, 'token_ids', lambda value:value-1)
        with self.assertRaisesRegex(ValueError, 'Token-alignment'):
            list(iter_chunks(self.root, verify_hashes=False))

    def test_empty_head_evidence_or_duplicate_rank_rejected(self):
        self.record['head_roundtrip_check'] = []
        self.commit_record()
        with self.assertRaisesRegex(ValueError, 'evidence'):
            verify_sample(self.root, self.item, 1)
        self.record['head_roundtrip_check'] = [{'rank':0, 'rows_checked':3, 'max_abs_logit_error':0}]*2
        self.commit_record()
        with self.assertRaisesRegex(ValueError, 'rank'):
            verify_sample(self.root, self.item, 1)

    def test_hc_evidence_requires_every_chunk_layer_and_rank(self):
        import copy
        original = self.record['hc_boundary_checks']
        variants = [[], original[:-1], [original[0], original[0]]]
        missing = copy.deepcopy(original)
        missing[0]['checks'].pop()
        variants.append(missing)
        for field, value in (('max_abs_error',1.0), ('local_rows_checked',[]), ('rank',1)):
            changed = copy.deepcopy(original)
            changed[0]['checks'][0][field] = value
            variants.append(changed)
        for evidence in variants:
            self.record['hc_boundary_checks'] = evidence
            self.commit_record()
            self.commit_manifest()
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                list(iter_chunks(self.root))

    def test_head_reference_fields_and_finite_values_required(self):
        self.alter_tensor(0, 'head_check_top_ids', None)
        with self.assertRaisesRegex(ValueError, 'head_check_top_ids'):
            list(iter_chunks(self.root))

    def test_invalid_position_axes_rejected(self):
        self.record['chunks'][0]['position_axes'] = 0
        self.commit_record()
        with self.assertRaisesRegex(ValueError, 'invalid chunk'):
            verify_sample(self.root, self.item, 1)


class PathTests(unittest.TestCase):
    def test_relative_paths_cannot_escape_or_follow_external_symlinks(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory)
            (root/'link').symlink_to(outside, target_is_directory=True)
            for name in ('../record.json', str(root/'inside.json'), 'link/record.json', '', '.'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    safe_path(root, name)
            self.assertEqual(safe_path(root, 'sample/record.json'), root/'sample/record.json')


if __name__ == '__main__':
    unittest.main()
