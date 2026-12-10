# SPDX-License-Identifier: Apache-2.0
"""Deferred two-rank SUM consumed by the kernel that reads the partial.

Inside a model forward the peer communicator can publish a small BF16 TP
partial and return it unreduced. The kernel that consumes the partial then
reads the peer slot itself and adds it before any other arithmetic, which
removes one launch and one round trip.

Only op implementations that run outside the traced model touch this state:
the communicator's reduce entry and the fused reader. The all-reduce and the
reader both execute at dispatch time, so a worker's single execution thread
serializes every access; no lock or thread-local is involved.

The handoff is by object identity: the communicator keeps the returned tensor
and the consumer must present the same tensor. A pending entry that the
consumer never claims is a programming error; the communicator reports it
instead of silently returning a local partial.
"""

_BLOCK_WIDTH = 0
_PENDING: tuple[object, int, int] | None = None
_MATERIALIZE = None


def set_block_width(width: int) -> None:
    """Declare the model's single-token block width for deferred reductions."""
    global _BLOCK_WIDTH
    _BLOCK_WIDTH = int(width)


def block_width() -> int:
    return _BLOCK_WIDTH


def set_materializer(materialize) -> None:
    """Register the fallback that reduces a pending partial in place."""
    global _MATERIALIZE
    _MATERIALIZE = materialize


def register_pending(tensor, local_address: int, remote_address: int):
    """Keep ``tensor`` as the consumer input; returns the previous pending entry."""
    global _PENDING
    previous = _PENDING
    _PENDING = (tensor, local_address, remote_address)
    return previous


def take_pending(tensor) -> tuple[int, int] | None:
    """Addresses of the peer pair when ``tensor`` is the outstanding partial."""
    global _PENDING
    pending = _PENDING
    if pending is None or pending[0] is not tensor:
        return None
    _PENDING = None
    return pending[1], pending[2]


def materialize_pending(tensor) -> bool:
    """Reduce a claimed-but-unfused partial in place; True when it was pending."""
    pair = take_pending(tensor)
    if pair is None:
        return False
    if _MATERIALIZE is None:
        raise RuntimeError("peer partial was deferred without a materializer")
    _MATERIALIZE(pair[0], pair[1], tensor)
    return True
