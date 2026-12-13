"""Opt-in collection of the first seven proposals for locally tagged B1 requests."""
import json
from pathlib import Path
import re


class FirstProposal:
    def init_worker_extension(self):
        from vllm.distributed import get_tp_group
        from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

        if get_tp_group().rank_in_group != 0:
            return
        original = AscendDFlash2Speculator.propose

        def propose(speculator, input_batch, *args, **kwargs):
            tokens = original(speculator, input_batch, *args, **kwargs)
            if input_batch.num_reqs == 1 and input_batch.has_prefill:
                match = re.search(r"df-eval-[0-9a-f]{32}", input_batch.req_ids[0])
                if match and (input_batch.num_computed_prefill_tokens_np[0]
                              + input_batch.num_scheduled_tokens[0] >= input_batch.prefill_len_np[0]):
                    path = Path("/df-eval") / match.group()
                    if path.with_suffix(".pending").is_file():
                        path.with_suffix(".json").write_text(json.dumps(tokens[0].tolist()))
            return tokens

        AscendDFlash2Speculator.propose = propose
