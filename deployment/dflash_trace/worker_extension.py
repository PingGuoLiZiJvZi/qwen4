"""Eager dispatch compatibility confined to the offline teacher workers."""


def register_no_tensor_fallback(namespace, name, implementation):
    """Preserve the original implementation for ops with no tensor dispatch key."""
    import torch
    qualified = f'{namespace}::{name}'
    for key in ('CompositeExplicitAutograd', 'CompositeImplicitAutograd'):
        if torch._C._dispatch_has_kernel_for_dispatch_key(qualified, key):
            return None
    library = torch.library.Library(namespace, 'IMPL', 'CompositeExplicitAutograd')
    library.impl(name, implementation)
    return library


class TraceWorkerExtension:
    def init_worker_extension(self):
        # Called after init_device and before load_model/profile_run. The normal
        # graph-serving path resolves this PrivateUse1 op during compilation;
        # eager has no input tensor from which to choose that dispatch key.
        from vllm_ascend.ops.register_custom_ops import _prefetch_join_impl
        self._qwen4_trace_dispatch_library = register_no_tensor_fallback(
            'vllm', 'qwen4_exp_prefetch_join', _prefetch_join_impl)

    def destroy_worker_extension(self):
        library = getattr(self, '_qwen4_trace_dispatch_library', None)
        if library is not None:
            library._destroy()
            self._qwen4_trace_dispatch_library = None

    def qwen4_trace_install(self, layer_ids, output_dir):
        from dflash_trace.capture import install
        return install(self, layer_ids, output_dir)

    def qwen4_trace_begin(self, record):
        from dflash_trace.capture import begin
        return begin(self, record)

    def qwen4_trace_finish(self):
        from dflash_trace.capture import finish
        return finish(self)

    def qwen4_trace_verify_head(self, chunks):
        from dflash_trace.capture import verify_head
        return verify_head(self, chunks)

    def qwen4_trace_close(self):
        from dflash_trace.capture import close
        return close(self)
