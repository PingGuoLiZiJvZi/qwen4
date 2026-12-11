# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
# AscendMTPSpeculator layers the shared Ascend draft loop
# (AscendTargetDependentARSpeculator) on upstream MTPSpeculator. All MLA-specific
# handling lives in the base, gated by is_mla.
from typing import Any

import torch
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.draft_vocab_shortlist import bind_draft_shortlist

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator (MLA draft). All MLA handling is in the base
    (AscendTargetDependentARSpeculator)"""

    def load_draft_model(self, target_model, target_attn_layer_names):
        # load_eagle_model replaces the constructor's draft head with target's
        # shared owner. Bind only after that operation and before graph capture.
        draft_model = super().load_draft_model(target_model, target_attn_layer_names)
        if get_ascend_config().enable_dynamic_draft_vocab_shortlist:
            shortlist = bind_draft_shortlist(self.vllm_config, target_model, draft_model)
            self.draft_vocab_shortlist = shortlist
            self.publish_draft_shortlist = shortlist.publish_from_sampler
        return draft_model

    def propose(
        self,
        input_batch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs=None,
        is_profile: Any = None,
        num_speculative_tokens: int | None = None,
    ):
        shortlist = getattr(self, "draft_vocab_shortlist", None)
        if shortlist is not None:
            shortlist.begin_proposal(input_batch, dummy_run=dummy_run)
        try:
            return super().propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync_state,
                dummy_run, skip_attn_for_dummy_run, mm_inputs,
                is_profile=is_profile, num_speculative_tokens=num_speculative_tokens,
            )
        finally:
            if shortlist is not None:
                shortlist.end_proposal(dummy_run=dummy_run)
