import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from dflash_trace.records import infer_spans, normalize_record, read_records, validate_record


class Tokenizer:
    tokens = {10:'<|im_start|>',11:'<|im_end|>',12:'user',13:'assistant',14:'\n',
              15:'问题',16:'<think>',17:'思考',18:'</think>',19:'回答',20:'system'}

    def convert_tokens_to_ids(self, text):
        return next((key for key, value in self.tokens.items() if value == text), None)

    def convert_ids_to_tokens(self, index):
        return self.tokens.get(index)

    def decode(self, ids, **kwargs):
        return ''.join(self.tokens[i] for i in ids)

    def encode(self, text, **kwargs):
        return [self.convert_tokens_to_ids(text)]


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()
        self.ids = [10,12,14,15,11,10,13,14,16,17,18,19,11]

    def test_chat_exact_ids_and_unshifted_masks(self):
        record = normalize_record({'token_ids':self.ids}, self.tokenizer)
        self.assertEqual(record['token_ids'], self.ids)
        # Qwen4 pre-fills <think>, but predicts the reasoning, closer, and EOS.
        self.assertEqual(record['loss_mask'], [0]*9+[1]*4)
        self.assertEqual(record['reasoning_mask'], [0]*8+[1]*3+[0]*2)
        self.assertEqual(record['role_spans'][1]['start'], 8)
        self.assertEqual(record['document_offsets'], [0,13])
        record['token_ids'][0] = 1
        self.assertEqual(self.ids[0], 10)

    def test_truncated_thinking_is_preserved(self):
        record = normalize_record({'token_ids':self.ids[:10]}, self.tokenizer)
        self.assertEqual(record['reasoning_mask'], [0]*8+[1,1])

    def test_eos_does_not_become_reasoning_on_unclosed_think(self):
        record = normalize_record({'token_ids':self.ids[:10]+[11]}, self.tokenizer)
        self.assertEqual(record['reasoning_mask'][-3:], [1,1,0])

    def test_explicit_raw_tokens_need_no_chat_retokenization(self):
        record = normalize_record({'token_ids':[1,2,3], 'loss_mask':[0,1,1],
                                   'reasoning_mask':[0,0,0]}, self.tokenizer)
        self.assertEqual(record['token_ids'], [1,2,3])
        for fields in ({'token_ids':[1,2,3]}, {'token_ids':[1,2,3], 'loss_mask':[0,1,1]}):
            with self.assertRaises(ValueError):
                normalize_record(fields, self.tokenizer)

    def test_explicit_loss_mask_does_not_lose_chat_roles_or_thinking(self):
        record = normalize_record({'token_ids':self.ids, 'loss_mask':[0]*9+[1]*4}, self.tokenizer)
        self.assertEqual([span['role'] for span in record['role_spans']], ['user','assistant'])
        self.assertEqual(record['reasoning_mask'][8:11], [1,1,1])

    def test_thinking_off_and_generation_prefix_follow_native_masks(self):
        ids = [10,13,14,16,18,19,11,14,10,12,14,15,11,14,10,13,14,16,18,19,11]
        record = normalize_record({'token_ids':ids, 'prompt_length':19,
                                   'chat_template_kwargs':{'enable_thinking':False}}, self.tokenizer)
        self.assertEqual(record['loss_mask'][3:7], [0,0,1,1])
        self.assertEqual(record['loss_mask'][17:], [0,0,1,1])
        self.assertEqual(record['loss_mask'][7:17], [0]*10)

    def test_invalid_masks_positions_and_spans_rejected(self):
        for update in (
            {'loss_mask':[1]}, {'loss_mask':[0]*13}, {'loss_mask':[True]*13},
            {'reasoning_mask':[0.0]*13}, {'reasoning_mask':[0]*12},
            {'document_offsets':[0,5,13]}, {'prompt_length':True},
            {'role_spans':[{'role':'assistant','start':5,'end':13},
                           {'role':'user','start':8,'end':10}]},
            {'role_spans':[{'role':'assistant','start':5,'end':13,'header_start':-1}]},
            {'role_spans':{}}, {'token_ids':[-1]}, {'token_ids':[248320]}, {'token_ids':[True]},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                normalize_record({'token_ids':self.ids, **update}, self.tokenizer)

    def test_identity_cannot_hide_split_leak_or_modified_ids(self):
        train = normalize_record({'token_ids':self.ids, 'split':'train'}, self.tokenizer)
        test = normalize_record({'token_ids':self.ids, 'split':'test'}, self.tokenizer)
        self.assertEqual(train['storage_id'], test['storage_id'])
        train['token_ids'][-2] = 15
        with self.assertRaises(ValueError):
            validate_record(train, require_identity=True)

    def test_trailing_nonprotocol_tokens_rejected(self):
        with self.assertRaises(ValueError):
            infer_spans(self.ids+[19], self.tokenizer)

    def test_jsonl_requires_objects_and_reports_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'input.jsonl'
            path.write_text('\n'+json.dumps({'token_ids':[1]})+'\n[]\n')
            iterator = read_records(path)
            self.assertEqual(next(iterator), {'token_ids':[1]})
            with self.assertRaisesRegex(ValueError, ':3:'):
                next(iterator)


@unittest.skipUnless(os.environ.get('QWEN4_TOKENIZER_PATH'), 'set QWEN4_TOKENIZER_PATH for real slow-tokenizer tests')
class NativeTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(os.environ['QWEN4_TOKENIZER_PATH'], trust_remote_code=True, use_fast=False)
        package = type(cls.tokenizer).__module__.rsplit('.', 1)[0]
        cls.encoder_type = importlib.import_module(package+'.encoding_qwen4').Qwen4ChatEncoder

    def test_masks_match_native_segment_labels_on_and_off(self):
        for thinking in (True, False):
            messages = [{'role':'user','content':'题目'},
                        {'role':'assistant','reasoning_content':'思考' if thinking else '', 'content':'回答'}]
            ids, labels = self.encoder_type(self.tokenizer).render_tokens_and_labels(messages, enable_thinking=thinking)
            record = normalize_record({'token_ids':ids, 'chat_template_kwargs':{'enable_thinking':thinking}}, self.tokenizer)
            self.assertEqual(record['loss_mask'], [int(value != -100) for value in labels])
            self.assertEqual(record['token_ids'], ids)

    def test_generated_token_prefix_keeps_exact_ids_and_masks(self):
        for thinking in (True, False):
            prompt = self.tokenizer.apply_chat_template([{'role':'user','content':'题目'}], tokenize=True,
                                                       add_generation_prompt=True, enable_thinking=thinking)
            tail = ('思考</think>' if thinking else '')+'回答<|im_end|>'
            generated = self.tokenizer.encode(tail)
            record = normalize_record({'token_ids':prompt+generated, 'prompt_length':len(prompt),
                                       'chat_template_kwargs':{'enable_thinking':thinking}}, self.tokenizer)
            self.assertEqual(record['token_ids'], prompt+generated)
            self.assertFalse(any(record['loss_mask'][:len(prompt)]))
            self.assertEqual(record['loss_mask'][len(prompt):], [1]*len(generated))


if __name__ == '__main__':
    unittest.main()
