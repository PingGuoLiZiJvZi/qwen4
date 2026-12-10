# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager, ModelCudaGraphManager


@pytest.mark.parametrize("requires_update", [False, True, None])
def test_fixed_buffer_backend_preserves_parent_replay_and_legacy_default(requires_update):
    manager = ModelAclGraphManager.__new__(ModelAclGraphManager)
    manager.update_stream = MagicMock()
    manager.vllm_config = object()
    manager.model_runner = SimpleNamespace(dp_size=1, speculative_config=None)
    backend = SimpleNamespace()
    if requires_update is not None:
        backend.requires_graph_param_update = requires_update
    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL)
    current_stream = object()
    forward_context = object()
    module = "vllm_ascend.worker.v2.aclgraph_utils"
    with (
        patch.object(ModelCudaGraphManager, "run_fullgraph", return_value="result") as parent,
        patch(f"{module}.torch.npu.current_stream", return_value=current_stream),
        patch(f"{module}.set_current_vllm_config", return_value=nullcontext()),
        patch(f"{module}.set_forward_context", return_value=nullcontext()),
        patch(f"{module}.get_forward_context", return_value=forward_context),
        patch(f"{module}.update_full_graph_params") as update,
    ):
        assert manager._graph_relay(backend, desc, 1, {}) == "result"
    parent.assert_called_once_with(desc)
    if requires_update is False:
        manager.update_stream.wait_stream.assert_not_called()
        update.assert_not_called()
    else:
        manager.update_stream.wait_stream.assert_called_once_with(current_stream)
        update.assert_called_once_with(backend, manager.update_stream, forward_context, 1, manager.vllm_config, None)
