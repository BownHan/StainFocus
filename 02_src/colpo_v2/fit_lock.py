"""Cross-process exclusion for one immutable experiment checkpoint directory."""
from contextlib import contextmanager
import fcntl
from pathlib import Path


@contextmanager
def training_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
