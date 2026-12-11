"""CPU-side token-exact records, masks, and atomic metadata."""
import hashlib
import json
import os
from pathlib import Path


SCHEMA = 'qwen4-dflash-hc-v1'
VOCAB_SIZE = 248320
ROLES = ('system', 'user', 'assistant', 'tool', 'developer')
SPLITS = ('train', 'validation', 'test')


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def token_identity(token_ids):
    return hashlib.sha256(json.dumps(token_ids, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.partial')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _single_id(tokenizer, token):
    value = tokenizer.convert_tokens_to_ids(token)
    if value is None or tokenizer.convert_ids_to_tokens(value) != token:
        raise ValueError(f'Tokenizer missing required control token {token}')
    return int(value)


def infer_spans(token_ids, tokenizer):
    """Parse control tokens, never re-encode message text or generated output."""
    start_id = _single_id(tokenizer, '<|im_start|>')
    end_id = _single_id(tokenizer, '<|im_end|>')
    starts = [i for i, token in enumerate(token_ids) if token == start_id]
    if not starts:
        raise ValueError('Raw token records require role_spans or explicit loss_mask')
    if starts[0] != 0:
        raise ValueError('Unexpected tokens before the first Qwen chat header')
    spans = []
    for ordinal, start in enumerate(starts):
        limit = starts[ordinal+1] if ordinal+1 < len(starts) else len(token_ids)
        header_end = None
        role = None
        for end in range(start+2, min(limit, start+32)+1):
            header = tokenizer.decode(token_ids[start+1:end], skip_special_tokens=False)
            if '\n' in header:
                before, after = header.split('\n', 1)
                if after:
                    raise ValueError('A token crosses the header/body boundary; provide explicit role_spans')
                role, header_end = before.strip(), end
                break
        if role not in ROLES or header_end is None:
            raise ValueError('Malformed Qwen chat header; provide explicit role_spans')
        end = next((i+1 for i in range(header_end, limit) if token_ids[i] == end_id), limit)
        if end < limit and tokenizer.decode(token_ids[end:limit], skip_special_tokens=False).strip():
            raise ValueError('Unexpected tokens between Qwen chat turns')
        spans.append({'role':role, 'start':header_end, 'end':end, 'header_start':start})
    return spans


def _validate_spans(spans, length):
    if not isinstance(spans, list):
        raise ValueError('role_spans must be an array')
    previous_end = 0
    for span in spans:
        if (not isinstance(span, dict) or span.get('role') not in ROLES
                or type(span.get('start')) is not int or type(span.get('end')) is not int
                or not previous_end <= span['start'] <= span['end'] <= length):
            raise ValueError('Role spans must be ordered, nonoverlapping token intervals')
        if 'header_start' in span and (type(span['header_start']) is not int
                or not previous_end <= span['header_start'] <= span['start']):
            raise ValueError('Invalid role header boundary')
        previous_end = span['end']


def _validate_mask(mask, length, name):
    if (not isinstance(mask, list) or len(mask) != length
            or any(type(value) is not int or value not in (0, 1) for value in mask)):
        raise ValueError(f'{name} must be a binary token-aligned integer array')


def validate_record(record, require_identity=False):
    """Validate metadata without a tokenizer; also used by resume and readers."""
    if not isinstance(record, dict):
        raise ValueError('Each record must be a JSON object')
    ids = record.get('token_ids')
    if (not isinstance(ids, list) or not ids
            or any(type(value) is not int or not 0 <= value < VOCAB_SIZE for value in ids)):
        raise ValueError('token_ids must be nonempty exact Qwen4 vocabulary IDs')
    length = len(ids)
    _validate_spans(record.get('role_spans', []), length)
    for name in ('loss_mask', 'reasoning_mask'):
        _validate_mask(record.get(name), length, name)
    if not any(record['loss_mask']):
        raise ValueError('No assistant target tokens selected')
    if record.get('document_offsets') != [0, length]:
        raise ValueError('One JSONL record must represent exactly one conversation/document')
    if record.get('split') not in SPLITS:
        raise ValueError('split must be train, validation, or test')
    if 'prompt_length' in record and (type(record['prompt_length']) is not int
            or not 0 <= record['prompt_length'] <= length):
        raise ValueError('prompt_length must be a token boundary within the sequence')
    if require_identity:
        if record.get('schema') != SCHEMA or record.get('storage_id') != token_identity(ids):
            raise ValueError('Record identity/schema mismatch')
        if not isinstance(record.get('sample_id'), str) or not isinstance(record.get('source_id'), str):
            raise ValueError('Sample and source identity must be strings')


def normalize_record(record, tokenizer, ordinal=0):
    if not isinstance(record, dict):
        raise ValueError('Each record must be a JSON object')
    ids = record.get('token_ids')
    if (not isinstance(ids, list) or not ids
            or any(type(value) is not int or not 0 <= value < VOCAB_SIZE for value in ids)):
        raise ValueError('token_ids must be nonempty exact Qwen4 vocabulary IDs')
    spans = record.get('role_spans')
    if spans is None:
        # Even an explicit loss mask must retain roles/thinking on native chats.
        start_id = _single_id(tokenizer, '<|im_start|>')
        spans = infer_spans(ids, tokenizer) if start_id in ids or 'loss_mask' not in record else []
    _validate_spans(spans, len(ids))
    spans = [dict(span) for span in spans]
    if record.get('document_offsets', [0, len(ids)]) != [0, len(ids)]:
        raise ValueError('One JSONL record must represent exactly one conversation/document')
    prompt_length = record.get('prompt_length')
    if prompt_length is not None and (type(prompt_length) is not int or not 0 <= prompt_length <= len(ids)):
        raise ValueError('prompt_length must be a token boundary within the sequence')
    template = record.get('chat_template_kwargs') or {}
    if not isinstance(template, dict):
        raise ValueError('chat_template_kwargs must be an object')
    thinking_off = template.get('enable_thinking') is False or template.get('reasoning_effort') == 'off'
    opening = _single_id(tokenizer, '<think>')
    closing = _single_id(tokenizer, '</think>')
    end_id = _single_id(tokenizer, '<|im_end|>')
    loss = record.get('loss_mask')
    if loss is None:
        loss = [0]*len(ids)
        for span in spans:
            if span['role'] != 'assistant':
                continue
            start, end = span['start'], span['end']
            loss[start:end] = [1]*(end-start)
            # Match Qwen4ChatEncoder: the leading think opener is prefilled;
            # the empty closer is also prefilled when thinking is disabled.
            if start < end and ids[start] == opening:
                loss[start] = 0
                if thinking_off and start+1 < end and ids[start+1] == closing:
                    loss[start+1] = 0
            # The final generation prefix can contain additional forced tokens.
            if prompt_length is not None and span is spans[-1]:
                loss[start:min(end, prompt_length)] = [0]*max(0, min(end, prompt_length)-start)
    _validate_mask(loss, len(ids), 'loss_mask')
    thinking = record.get('reasoning_mask')
    if thinking is None:
        if not spans:
            raise ValueError('Non-chat raw records require explicit reasoning_mask or role_spans')
        thinking = [0]*len(ids)
        for span in spans:
            if span['role'] != 'assistant':
                continue
            active = False
            for index in range(span['start'], span['end']):
                if ids[index] == opening:
                    active = True
                if ids[index] == end_id:
                    active = False
                thinking[index] = int(active)
                if ids[index] == closing:
                    active = False
    _validate_mask(thinking, len(ids), 'reasoning_mask')
    identity = token_identity(ids)
    out = dict(record)
    out.setdefault('sampling', {'mode':'external-exact-token-replay','parameters':'not supplied'})
    out.update(token_ids=list(ids), loss_mask=list(loss), reasoning_mask=list(thinking), role_spans=spans,
               sample_id=str(record.get('sample_id', identity)), storage_id=identity,
               source_id=str(record.get('source_id', 'user-provided')), split=record.get('split', 'train'),
               document_offsets=[0,len(ids)], schema=SCHEMA, ordinal=ordinal)
    validate_record(out, require_identity=True)
    return out


def read_records(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError('expected an object')
            except ValueError as exc:
                raise ValueError(f'{path}:{line_number}: invalid JSON object') from exc
            yield record
