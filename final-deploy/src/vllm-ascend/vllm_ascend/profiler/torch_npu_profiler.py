#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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

from contextlib import suppress
from typing import Any

import torch_npu
from vllm.config import ProfilerConfig
from vllm.profiler.wrapper import WorkerProfiler

from vllm_ascend.ascend_config import get_ascend_config


class TorchNPUProfilerWrapper(WorkerProfiler):
    """Subclass of vLLM ``WorkerProfiler`` that wires in ``torch_npu.profiler``."""

    def __init__(self, profiler_config: ProfilerConfig, trace_name: str) -> None:
        super().__init__(profiler_config)
        self._profiler_config = profiler_config
        self._trace_name = trace_name
        # torch_npu.profile.__del__ calls global stop even if never started.
        # Do not allocate an instance that set_profiler_kwargs immediately drops.
        self.profiler: Any = None
        self._profiler_kwargs: dict | None = None

    def set_output_name(self, worker_name: str) -> None:
        self._trace_name = worker_name

    def set_profiler_kwargs(self, profiler_kwargs: dict | None) -> None:
        # A stopped torch_npu profiler cannot change its hardware counters.
        # Create a fresh instance for each session, also applying its output name.
        with self._lifecycle_lock:
            if self._active:
                raise RuntimeError("Cannot configure an active NPU profiler session.")
            options = self._validate_profiler_kwargs(profiler_kwargs)
            if self.profiler is not None:
                # Retain the old object if stopping fails: dropping a live
                # instance can stop a later session during cyclic collection.
                if not self.profiler.stopped:
                    self.profiler.stop()
                if not self.profiler.stopped:
                    raise RuntimeError("Previous NPU profiler did not stop.")
                self.profiler = None
            self._profiler_kwargs = options

    @staticmethod
    def _validate_profiler_kwargs(profiler_kwargs: dict | None) -> dict:
        options = profiler_kwargs or {}
        unknown = options.keys() - {"aic_metrics", "l2_cache", "activities"}
        if unknown:
            raise ValueError(f"Unsupported NPU profiler kwargs: {sorted(unknown)}")
        metric_name = options.get("aic_metrics", "PipeUtilization")
        metric_names = (
            "PipeUtilization",
            "ArithmeticUtilization",
            "Memory",
            "MemoryL0",
            "MemoryUB",
            "ResourceConflictRatio",
            "L2Cache",
            "MemoryAccess",
            "AiCoreNone",
        )
        if metric_name not in metric_names:
            raise ValueError(f"Unsupported aic_metrics: {metric_name!r}; choose from {metric_names}")
        l2_cache = options.get("l2_cache", False)
        if not isinstance(l2_cache, bool):
            raise ValueError("l2_cache must be a bool.")
        activity_names = options.get("activities", ["CPU", "NPU"])
        if (
            not isinstance(activity_names, list)
            or not activity_names
            or any(name not in ("CPU", "NPU") for name in activity_names)
        ):
            raise ValueError("activities must be a nonempty list containing CPU and/or NPU.")

        return {**options, "activities": list(activity_names)}

    @staticmethod
    def _create_profiler(
        profiler_config: ProfilerConfig, trace_name: str, profiler_kwargs: dict | None = None
    ) -> Any:
        if profiler_config.profiler != "torch":
            raise RuntimeError(f"Unrecognized profiler: {profiler_config.profiler}")
        if not profiler_config.torch_profiler_dir:
            raise RuntimeError("torch_profiler_dir cannot be empty.")
        msmonitor_use_daemon = False
        with suppress(RuntimeError):
            msmonitor_use_daemon = get_ascend_config().msmonitor_use_daemon
        if msmonitor_use_daemon:
            raise RuntimeError(
                "additional_config.msmonitor_use_daemon and torch profiler cannot be enabled at the same time."
            )

        options = TorchNPUProfilerWrapper._validate_profiler_kwargs(profiler_kwargs)
        metric_name = options.get("aic_metrics", "PipeUtilization")
        l2_cache = options.get("l2_cache", False)
        activity_names = options["activities"]

        experimental_config = torch_npu.profiler._ExperimentalConfig(
            export_type=torch_npu.profiler.ExportType.Text,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            msprof_tx=False,
            aic_metrics=getattr(torch_npu.profiler.AiCMetrics, metric_name),
            l2_cache=l2_cache,
            op_attr=False,
            data_simplification=True,
            record_op_args=False,
            gc_detect_threshold=None,
        )

        return torch_npu.profiler.profile(
            activities=[getattr(torch_npu.profiler.ProfilerActivity, name) for name in activity_names],
            with_stack=False,
            profile_memory=profiler_config.torch_profiler_with_memory,
            # NOTE: torch_npu.profiler.with_modules is equivalent to torch.profiler.with_stack.
            # The with_stack option in torch_npu.profiler introduces significant time overhead.
            with_modules=profiler_config.torch_profiler_with_stack,
            experimental_config=experimental_config,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                profiler_config.torch_profiler_dir,
                worker_name=trace_name,
            ),
        )

    def _start(self) -> None:
        if self.profiler is None or self.profiler.stopped:
            self.profiler = self._create_profiler(
                self._profiler_config, self._trace_name, self._profiler_kwargs
            )
        self.profiler.start()

    def _stop(self) -> None:
        if self.profiler is not None:
            self.profiler.stop()

    def _profiler_step(self) -> bool:
        return True
