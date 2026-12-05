"""Private child-process supervision; not an OS sandbox or whole-job deadline."""
import math
import os
import subprocess
import threading
import time
from .._workspace import ProductionError

DEFAULT_WORKER_TIMEOUT = 120.0
MIN_WORKER_TIMEOUT = 0.05
MAX_WORKER_TIMEOUT = 600.0
POLL_SECONDS = 0.05
TERMINATE_GRACE = 0.5
KILL_GRACE = 2.0

class WorkerError(ProductionError):
    """Stable worker failure code; diagnostic detail is not an API contract."""
    def __init__(self, code, detail):
        self.code = code
        super().__init__(f'{code}: {detail}')

class CancellationToken:
    """Thread-safe, one-shot cooperative request to stop isolated production."""
    __slots__ = ('_event',)
    def __init__(self):
        self._event = threading.Event()
    def cancel(self):
        self._event.set()
    @property
    def cancelled(self):
        return self._event.is_set()

def validate_controls(timeout, cancellation):
    if timeout is None:
        timeout = DEFAULT_WORKER_TIMEOUT
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or not MIN_WORKER_TIMEOUT <= timeout <= MAX_WORKER_TIMEOUT:
        raise ProductionError('worker_timeout must be finite seconds in [0.05, 600]')
    if cancellation is not None and type(cancellation) is not CancellationToken:
        raise ProductionError('cancellation must be a CancellationToken')
    return float(timeout)

def check_cancel(cancellation):
    if cancellation is not None and cancellation.cancelled:
        raise WorkerError('WORKER_CANCELLED', 'cancellation requested')

def _stop_and_reap(proc):
    """Escalate to kill after a short grace. Never claim success if reap fails."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        pass
    except OSError:
        # Try the stronger operation even if termination is denied.
        pass
    try:
        proc.wait(timeout=TERMINATE_GRACE)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    except OSError as exc:
        raise WorkerError('WORKER_REAP_FAILED', 'kill failed; child may remain alive') from exc
    try:
        proc.wait(timeout=KILL_GRACE)
    except subprocess.TimeoutExpired as exc:
        raise WorkerError('WORKER_REAP_FAILED', 'child did not exit after kill') from exc

def execute_worker(command, *, timeout=None, cancellation=None):
    """Wait on exactly one child, with monotonic deadline and bounded escalation.

    Deadline begins before launch. OS process creation, uninterruptible kernel
    waits, external media, and supervisor-side work are not hard-bounded here.
    No child-tree guarantee; the fixed rendering worker spawns no subprocesses.
    """
    seconds = validate_controls(timeout, cancellation)
    check_cancel(cancellation)
    deadline = time.monotonic() + seconds
    try:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                close_fds=True, start_new_session=(os.name == 'posix'))
    except OSError as exc:
        raise WorkerError('WORKER_LAUNCH_FAILED', type(exc).__name__) from exc
    try:
        while True:
            check_cancel(cancellation)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerError('WORKER_TIMEOUT', f'worker exceeded {seconds:g} s deadline')
            try:
                proc.wait(timeout=min(POLL_SECONDS, remaining))
            except subprocess.TimeoutExpired:
                continue
            check_cancel(cancellation)
            if time.monotonic() >= deadline:
                raise WorkerError('WORKER_TIMEOUT', f'worker exceeded {seconds:g} s deadline')
            return proc
    except KeyboardInterrupt as exc:
        raise WorkerError('WORKER_CANCELLED', 'supervisor interrupted') from exc
    finally:
        _stop_and_reap(proc)
