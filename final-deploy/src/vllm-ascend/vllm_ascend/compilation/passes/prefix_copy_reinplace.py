# SPDX-License-Identifier: Apache-2.0
"""Reinplace a proven nonaliasing hidden-state prefix publication after AOT.

Run through NGE's post-grad custom post pass, after it has discovered mutated
input placeholders. Unsupported graphs retain their original operations.
"""

from __future__ import annotations

import operator

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node

_PREFIX_BUFFER_SHAPE = (2048, 8192)
_FRESH_PRODUCER = "vllm::qwen4_exp_textgr_combine_mix_runtime"


def _storage_identity(value: FakeTensor) -> int:
    return value.untyped_storage()._cdata


def _same_dimension(end: object, dimension: object) -> bool:
    if isinstance(end, Node):
        end = end.meta.get("val")
    if type(end) is int and type(dimension) is int:
        return end == dimension
    if isinstance(end, torch.SymInt) and isinstance(dimension, torch.SymInt):
        return end.node.expr == dimension.node.expr
    return False


def _is_fresh_source(source: Node, destination_value: FakeTensor) -> bool:
    if (
        source.op != "call_function"
        or source.target is not operator.getitem
        or len(source.args) != 2
        or source.args[1] != 0
        or source.kwargs
    ):
        return False
    producer = source.args[0]
    if not isinstance(producer, Node) or producer.op != "call_function":
        return False
    schema = getattr(producer.target, "_schema", None)
    if (
        schema is None
        or schema.name != _FRESH_PRODUCER
        or schema.is_mutable
        or len(schema.returns) != 3
        or any(result.alias_info is not None for result in schema.returns)
    ):
        return False
    value = source.meta.get("val")
    return (
        isinstance(value, FakeTensor)
        and value.fake_mode is destination_value.fake_mode
        and value.dtype is torch.bfloat16
        and value.ndim == 2
        and type(value.shape[1]) is int
        and value.shape[1] == _PREFIX_BUFFER_SHAPE[1]
        and _storage_identity(value) != _storage_identity(destination_value)
    )


def _is_unused_prefix_view(node: Node, destination: Node, end: object) -> bool:
    return (
        node.op == "call_function"
        and node.target == torch.ops.aten.slice.Tensor
        and len(node.args) in (4, 5)
        and node.args[:4] == (destination, 0, 0, end)
        and (len(node.args) == 4 or node.args[4] == 1)
        and not node.kwargs
        and not node.users
    )


def reinplace_prefix_copies(
    graph_module: GraphModule, _example_inputs=None, _compiler_config=None
) -> GraphModule:
    """Replace only ``copy_(dst, slice_scatter(dst, fresh, 0, 0, n, 1))``.

    The full-size copy's result must be unused and the original input must
    have no other graph users or aliased placeholder inputs. This preserves
    the original base allocation and external alias-visible mutation.
    """
    graph = graph_module.graph
    matches = 0
    for scatter in list(graph.nodes):
        if (
            scatter.op != "call_function"
            or scatter.target != torch.ops.aten.slice_scatter.default
            or scatter.kwargs
            or len(scatter.args) not in (5, 6)
        ):
            continue
        destination, source, dim, start, end = scatter.args[:5]
        step = scatter.args[5] if len(scatter.args) == 6 else 1
        if (
            type(dim) is not int
            or dim != 0
            or type(start) is not int
            or start != 0
            or type(step) is not int
            or step != 1
            or not isinstance(destination, Node)
            or destination.op != "placeholder"
            or not isinstance(source, Node)
            or len(scatter.users) != 1
        ):
            continue
        copy_node = next(iter(scatter.users))
        if (
            copy_node.op != "call_function"
            or copy_node.target != torch.ops.aten.copy_.default
            or len(copy_node.args) not in (2, 3)
            or copy_node.args[:2] != (destination, scatter)
            or (len(copy_node.args) == 3 and copy_node.args[2] is not False)
            or copy_node.kwargs
            or copy_node.users
        ):
            continue
        # NGE's copy decomposition can leave the original prefix view dead.
        # It has no observer; reject every other extra destination user.
        dead_prefix_views = set(destination.users) - {scatter, copy_node}
        if any(
            not _is_unused_prefix_view(node, destination, end)
            for node in dead_prefix_views
        ):
            continue
        value = destination.meta.get("val")
        if (
            not isinstance(value, FakeTensor)
            or value.dtype is not torch.bfloat16
            or value.layout is not torch.strided
            or not all(type(size) is int for size in value.shape)
            or tuple(value.shape) != _PREFIX_BUFFER_SHAPE
            or tuple(value.stride()) != (_PREFIX_BUFFER_SHAPE[1], 1)
            or value.storage_offset() != 0
            or not _is_fresh_source(source, value)
            or not _same_dimension(end, source.meta["val"].shape[0])
        ):
            continue
        # Missing tensor metadata or an aliased input means no proof: fallback.
        storage = _storage_identity(value)
        aliases_known = True
        for node in graph.nodes:
            if node.op != "placeholder" or node is destination:
                continue
            other = node.meta.get("val")
            if other is None or (
                isinstance(other, torch.Tensor)
                and (
                    not isinstance(other, FakeTensor)
                    or _storage_identity(other) == storage
                )
            ):
                aliases_known = False
                break
        if not aliases_known:
            continue
        bound = end.meta["val"] if isinstance(end, Node) else end
        with value.fake_mode:
            prefix_value = torch.ops.aten.slice.Tensor(value, 0, 0, bound, 1)
        with graph.inserting_before(copy_node):
            prefix = graph.call_function(
                torch.ops.aten.slice.Tensor, (destination, 0, 0, end, 1)
            )
            prefix.meta = {"val": prefix_value}
            publication = graph.call_function(
                torch.ops.aten.copy_.default, (prefix, source)
            )
            publication.meta = dict(copy_node.meta, val=prefix_value)
        graph.erase_node(copy_node)
        graph.erase_node(scatter)
        for view in dead_prefix_views:
            graph.erase_node(view)
        matches += 1
    if matches:
        graph.lint()
        graph_module.recompile()
    graph_module.meta["prefix_copy_reinplace_count"] = matches
    return graph_module
