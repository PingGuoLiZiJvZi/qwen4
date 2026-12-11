"""Process-scoped single-writer lock; the lock inode is never unlinked."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

LOCK_NAME = '.dflash-trace.lock'


@contextmanager
def output_lock(output):
    output = Path(output)
    owner = output.stat()
    descriptor = os.open(output/LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another trace writer owns this output directory: {output}') from None
        if os.geteuid() == 0:
            os.fchown(descriptor, owner.st_uid, owner.st_gid)
        yield
    finally:
        # Closing also releases flock on exceptions and interpreter shutdown.
        os.close(descriptor)
