"""Opt-in generation then exact teacher-forced replay on a separate teacher."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

from dflash_trace.records import SCHEMA, digest_file, normalize_record, read_records
from dflash_trace.locking import LOCK_NAME, output_lock
from dflash_trace.provenance import (durable_json, load_trajectory,
                                     object_sha256, runtime_identity, save_trajectory,
                                     source_fingerprint)


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def fingerprint(model_path, layer_ids, args):
    model = Path(model_path)
    files = {}
    for name in ('config.json','generation_config.json','tokenizer.json','tokenizer_config.json','added_tokens.json','chat_template.jinja','model.safetensors.index.json','tiktoken.model','tokenization_qwen4.py','encoding_qwen4.py','processing_qwen4.py','qwen4_detector.py'):
        path = model/name
        if path.exists():
            files[name] = digest_file(path)
    index = model/'model.safetensors.index.json'
    weights = []
    if index.exists():
        names = sorted(set(json.loads(index.read_text())['weight_map'].values()))
    else:
        names = sorted(p.name for p in model.glob('*.safetensors'))
    for name in names:
        path = model/name
        stat = path.stat()
        item = {'file':name,'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
        if args.hash_weights:
            item['sha256'] = digest_file(path)
        weights.append(item)
    source = {}
    source_files = {}
    collector_files = {p.name:digest_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    for base in (Path('/workspace/src/vllm/vllm'),Path('/workspace/src/vllm-ascend/vllm_ascend')):
        package = source_fingerprint(base)
        source[base.parent.name] = package['sha256']
        source_files[base.parent.name] = package['files_sha256']
    identity = {'model_files_sha256':files,'weight_shards':weights,
                'weight_identity_mode':'full-sha256' if args.hash_weights else 'index-sha256+size+mtime_ns',
                'source_python_and_native_sha256':source,'source_files_sha256':source_files,
                'runtime':runtime_identity()}
    return {
        'schema':SCHEMA,'created_at':timestamp(),'checkpoint_identity':identity,
        'collector_files_sha256':collector_files,
        'checkpoint_fingerprint':hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),
        'layer_ids':layer_ids,'layer_boundary':'zero-based decoder block output after HC combine, before next block PLE/mixing',
        'target_hc_layout':['T',len(layer_ids),4,2048],'teacher_head_input_layout':['T',2048],
        'head_input_semantics':'final HC mixer output; directly consumed by original teacher compute_logits; no extra final norm',
        'feature_dtype':'bfloat16','token_dtype':'int32','tp':args.tp,'pp':1,'batch':1,
        'teacher_replay':{'speculative_decoding':False,'prefix_caching':False,'enforce_eager':True,'max_model_len':args.max_model_len,'max_num_batched_tokens':args.chunk_tokens,'replay_reserved_tokens':1,
                          'language_model_only':False,
                          'limit_mm_per_prompt':{'image':0,'video':0},
                          'worker_extension':'dflash_trace.worker_extension.TraceWorkerExtension'},
        'label_alignment':'unshifted raw rows; head_input[t] predicts token_ids[t+1]; training builds anchors/masks',
        'collector_config':{'pure_text':True,'max_generated_tokens':args.max_tokens,'temperature':args.temperature,'seed':args.seed},
        'samples':[], 'trajectories':{}, 'total_tokens':0, 'state':'initializing',
    }


def compatible(existing, proposed):
    fields = ('schema','checkpoint_fingerprint','layer_ids','layer_boundary','target_hc_layout','head_input_semantics','feature_dtype','tp','teacher_replay','collector_config','collector_files_sha256')
    if any(existing.get(k) != proposed.get(k) for k in fields):
        raise ValueError('Dataset manifest differs from this teacher/capture configuration; choose a new output directory')


def main():
    parser = argparse.ArgumentParser(description='Qwen4 BF16 HC teacher trace; explicit opt-in, separate replay process')
    parser.add_argument('mode', choices=['collect','replay'])
    parser.add_argument('--input',required=True,help='JSONL: messages (collect) or exact token_ids/masks (replay)')
    parser.add_argument('--output',required=True)
    parser.add_argument('--model',default='/model')
    parser.add_argument('--layers',default='1,19,37')
    parser.add_argument('--tp',type=positive,default=2)
    parser.add_argument('--max-model-len',type=positive,default=32768)
    parser.add_argument('--chunk-tokens',type=positive,default=2048)
    parser.add_argument('--max-tokens',type=positive,default=4096)
    parser.add_argument('--temperature',type=float,default=0.6)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--memory-utilization',type=float,default=0.85)
    parser.add_argument('--hash-weights',action='store_true',help='Hash full checkpoint shards once (can be costly); default fingerprints index and shard stats')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if not 0 <= args.temperature <= 2 or not 0 < args.memory_utilization < 1:
        parser.error('invalid temperature or memory utilization')
    try:
        layers = [int(x) for x in args.layers.split(',')]
    except ValueError:
        parser.error('layers must be sorted unique block IDs in [0,39]')
    if layers != sorted(set(layers)) or any(x not in range(40) for x in layers):
        parser.error('layers must be sorted unique block IDs in [0,39]')
    if args.max_model_len < 2:
        parser.error('max-model-len must reserve at least 1 replay output token')
    if args.chunk_tokens > args.max_model_len:
        parser.error('chunk-tokens must not exceed max-model-len')
    output = Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    with output_lock(output):
        return run(args,layers,output)


def validate_replay_length(token_ids, max_model_len):
    if len(token_ids) >= max_model_len:
        raise ValueError('Sample must satisfy T + 1 <= --max-model-len; reserve one replay output token, no silent truncation')


def teacher_prompt(tokenizer, messages, template_kwargs, max_tokens, max_model_len):
    if (not isinstance(messages,list) or not messages
            or any(not isinstance(m,dict) or not isinstance(m.get('content'),str) for m in messages)):
        raise ValueError('collect requires pure-text messages; use replay for exact prepared records')
    if messages[-1].get('role') == 'assistant':
        raise ValueError('collect expects a prompt ending before assistant generation; use replay for complete token records')
    template_kwargs = template_kwargs or {}
    if not isinstance(template_kwargs,dict) or set(template_kwargs) - {'enable_thinking','reasoning_effort','preserve_thinking'}:
        raise ValueError('Unsupported Qwen4 chat_template_kwargs; use enable_thinking/reasoning_effort/preserve_thinking')
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError('max_tokens must be a positive integer')
    prompt = tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                           return_dict=False,**template_kwargs)
    if not isinstance(prompt,list) or not prompt or any(type(x) is not int for x in prompt):
        raise ValueError('Qwen4 native chat tokenizer did not return exact integer IDs')
    available = max_model_len - len(prompt) - 1
    if max_tokens > available:
        raise ValueError(f'Prompt ({len(prompt)}) + requested output ({max_tokens}) + replay reserve (1) exceeds --max-model-len={max_model_len}; maximum output budget is {max(available,0)}')
    return prompt


def run(args, layers, output):
    owner = output.stat()
    manifest_path = output/'manifest.json'
    manifest = fingerprint(args.model,layers,args)
    if manifest_path.exists():
        if not args.resume:
            raise ValueError('output already has a manifest; use --resume explicitly')
        previous = json.loads(manifest_path.read_text())
        compatible(previous,manifest)
        manifest = previous
    elif any(p.name != LOCK_NAME for p in output.iterdir()):
        raise ValueError('output directory is not empty')
    llm = None
    capture = None
    try:
        manifest.pop('error',None)
        manifest.pop('completed_at',None)
        manifest.update(state='loading_teacher',updated_at=timestamp())
        manifest['launch_provenance'] = {'image_reference':os.environ.get('QWEN4_TRACE_IMAGE_REFERENCE')}
        manifest.setdefault('trajectories',{})
        input_identity = {'mode':args.mode,'sha256':digest_file(args.input)}
        if input_identity not in manifest.setdefault('inputs',[]):
            manifest['inputs'].append(input_identity)
        durable_json(manifest_path,manifest)
        if next(read_records(args.input), None) is None:
            raise ValueError('Input JSONL has no records')
        # Validate replay's cheap length boundary before importing/loading a teacher.
        if args.mode == 'replay':
            for source in read_records(args.input):
                if isinstance(source,dict) and isinstance(source.get('token_ids'),list):
                    validate_replay_length(source['token_ids'],args.max_model_len)
        # Import failures are recorded in the same failed-state/ownership path.
        from vllm import LLM, SamplingParams
        from dflash_trace import capture
        settings = {
            'enable_cpu_binding':False,
            'enable_peer_all_reduce':False,
            'ascend_compilation_config':{'enable_npugraph_ex':False,'enable_static_kernel':False,'enable_super_kernel':False},
        }
        llm = LLM(model=args.model, tokenizer_mode='qwen4', trust_remote_code=True,
                  dtype='bfloat16', tensor_parallel_size=args.tp,language_model_only=False,
                  limit_mm_per_prompt={'image':0,'video':0},
                  worker_extension_cls='dflash_trace.worker_extension.TraceWorkerExtension',
                  max_model_len=args.max_model_len,max_num_seqs=1,
                  max_num_batched_tokens=args.chunk_tokens,enforce_eager=True,
                  enable_prefix_caching=False,enable_chunked_prefill=True,
                  gpu_memory_utilization=args.memory_utilization,
                  mamba_ssm_cache_dtype='bfloat16',additional_config=settings,
                  engram_config={'cpu_offload':True,'dp_shared_memory':False},seed=args.seed)
        tokenizer = llm.get_tokenizer()
        import torch
        import vllm
        versions = dict(manifest['checkpoint_identity']['runtime']['packages'])
        versions.update(torch=torch.__version__,vllm=vllm.__version__)
        if manifest.get('runtime_versions') not in (None,versions):
            raise ValueError('Actual teacher runtime versions differ from the resumed dataset')
        manifest['runtime_versions'] = versions
        manifest['tokenizer_class'] = type(tokenizer).__module__+'.'+type(tokenizer).__name__
        manifest['capture_installation'] = llm.collective_rpc('qwen4_trace_install',args=(layers,str(output)))
        manifest.update(state='collecting',updated_at=timestamp())
        durable_json(manifest_path,manifest)
        completed = {row['storage_id']:row for row in manifest['samples']}
        for ordinal, source in enumerate(read_records(args.input)):
            if not isinstance(source,dict):
                raise ValueError('Every JSONL record must be an object')
            record = dict(source)
            source_key = object_sha256(source)
            trajectory_path = output/'trajectories'/(source_key+'.json')
            trajectory_index = manifest['trajectories'].get(source_key)
            if args.mode == 'collect' and (trajectory_path.exists() or trajectory_index is not None):
                record, trajectory_index = load_trajectory(trajectory_path,source_key,
                    manifest['checkpoint_fingerprint'],trajectory_index)
                if source_key not in manifest['trajectories']:
                    # Recover a durable trajectory whose manifest commit was interrupted.
                    manifest['trajectories'][source_key] = trajectory_index
                    durable_json(manifest_path,manifest)
            elif args.mode == 'collect':
                sampling = {'temperature':source.get('temperature',args.temperature),
                            'max_tokens':source.get('max_tokens',args.max_tokens),
                            'top_p':source.get('top_p',0.95),'top_k':source.get('top_k',20),
                            'seed':source.get('seed',args.seed)}
                params = SamplingParams(**sampling)
                prompt = teacher_prompt(tokenizer,source.get('messages'),
                    source.get('chat_template_kwargs'),sampling['max_tokens'],args.max_model_len)
                result = llm.generate({'prompt_token_ids':prompt},params,use_tqdm=False)[0]
                if list(result.prompt_token_ids) != prompt:
                    raise RuntimeError('Engine generation prompt differs from native Qwen4 template IDs')
                choice = result.outputs[0]
                record.update(token_ids=list(result.prompt_token_ids)+list(choice.token_ids),
                              sampling=sampling,finish_reason=choice.finish_reason,
                              stop_reason=choice.stop_reason,prompt_length=len(result.prompt_token_ids),
                              chat_template_kwargs=source.get('chat_template_kwargs') or {})
                record.pop('messages',None)
                validate_replay_length(record['token_ids'],args.max_model_len)
                manifest['trajectories'][source_key] = save_trajectory(trajectory_path,record,
                    source_key,manifest['checkpoint_fingerprint'])
                durable_json(manifest_path,manifest)
            record = normalize_record(record,tokenizer,ordinal)
            validate_replay_length(record['token_ids'],args.max_model_len)
            storage_id = record['storage_id']
            if storage_id in completed:
                from dflash_trace.verify import verify_sample
                verify_sample(output,completed[storage_id],len(layers),args.tp)
                existing_record = json.loads((output/completed[storage_id]['record']).read_text())
                if any(existing_record.get(k) != record.get(k) for k in ('token_ids','loss_mask','reasoning_mask','role_spans','split','source_id','sample_id','sampling','chat_template_kwargs')):
                    raise ValueError('Duplicate token sequence with conflicting masks/split/provenance')
                print(f'已完成，跳过：{storage_id}',flush=True)
                continue
            sample_dir = output/storage_id
            if sample_dir.exists():
                raise RuntimeError(f'Incomplete sample directory exists: {sample_dir}; move it aside before retry, no overwrite')
            print(f'回放样本 {ordinal}: {len(record["token_ids"])} tokens，selected HC {layers}',flush=True)
            llm.collective_rpc('qwen4_trace_begin',args=(record,))
            result = llm.generate({'prompt_token_ids':record['token_ids']},
                                  SamplingParams(max_tokens=1,temperature=0,ignore_eos=True),use_tqdm=False)[0]
            if list(result.prompt_token_ids) != record['token_ids']:
                raise RuntimeError('Engine prompt differs from exact replay IDs')
            ranks = llm.collective_rpc('qwen4_trace_finish')
            if any(row['rows'] != len(record['token_ids']) for row in ranks):
                raise RuntimeError('TP ranks disagree on captured row count')
            record['hc_boundary_checks'] = [{'rank':row['rank'],'checks':row['hc_boundary_checks']} for row in ranks]
            chunks = next(row['chunks'] for row in ranks if row['rank']==0)
            head_checks = llm.collective_rpc('qwen4_trace_verify_head',args=(chunks,))
            record['head_roundtrip_check'] = head_checks
            for chunk in chunks:
                chunk_path = output/chunk['file']
                chunk['sha256'] = digest_file(chunk_path)
                with chunk_path.open('rb') as stream:
                    os.fsync(stream.fileno())
            record.update(chunks=chunks,seq_len=len(record['token_ids']),
                          position_origin=0,truncation_policy='preserve valid prefix; no labels beyond end',
                          completed_at=timestamp())
            durable_json(sample_dir/'record.json',record)
            row = {'storage_id':storage_id,'sample_id':record['sample_id'],
                   'tokens':len(record['token_ids']),'split':record['split'],
                   'record':str((sample_dir/'record.json').relative_to(output)),
                   'record_sha256':digest_file(sample_dir/'record.json')}
            manifest['samples'].append(row)
            completed[storage_id] = row
            manifest.update(updated_at=timestamp(),total_tokens=sum(x['tokens'] for x in manifest['samples']))
            durable_json(manifest_path,manifest)
            print(f'已提交 {storage_id}，{len(chunks)} chunks',flush=True)
        manifest.update(state='complete',completed_at=timestamp())
        durable_json(manifest_path,manifest)
    except BaseException as exc:
        manifest.update(state='failed',error=str(exc) or type(exc).__name__,updated_at=timestamp())
        try:
            durable_json(manifest_path,manifest)
        except BaseException as commit_error:
            print(f'保存采集失败状态失败: {commit_error}',file=sys.stderr)
        raise
    finally:
        if llm is not None and capture is not None:
            try:
                llm.collective_rpc('qwen4_trace_close')
            except Exception as close_error:
                print(f'关闭 capture: {close_error}',file=sys.stderr)
        if os.geteuid() == 0:
            for path in output.rglob('*'):
                try:
                    os.chown(path,owner.st_uid,owner.st_gid,follow_symlinks=False)
                except OSError as ownership_error:
                    print(f'恢复文件属主失败 {path}: {ownership_error}',file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
