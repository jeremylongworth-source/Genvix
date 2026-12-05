"""Private local workspace primitives. Cooperative writers, not a security sandbox.

The scene directory is a trusted resolved anchor. Reject observable unsafe entries;
no protection against adversarial concurrent path replacement or remote filesystems.
"""
from contextlib import contextmanager
import errno
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import sys
import tempfile


class ProductionError(ValueError):
    pass


_RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(10)), *(f'LPT{i}' for i in range(10))}
_SEGMENT = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}\Z')
_RUN_ID = re.compile(r'[0-9a-f]{64}\Z')


def _reparse(s):
    return bool(getattr(s, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _directory(s):
    return stat.S_ISDIR(s.st_mode) and not _reparse(s)


def _regular(s):
    return stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and not _reparse(s)


def _entry(p):
    try:
        return p.lstat()
    except FileNotFoundError:
        return None


def check_file(p):
    """Missing is allowed, existing entries must be ordinary single-link files."""
    s = _entry(p)
    if s is not None and not _regular(s):
        raise ProductionError('unsafe run entry: ' + p.name)
    return s


def _parts(raw):
    if not isinstance(raw, str) or PureWindowsPath(raw).drive:
        raise ProductionError('unsafe output directory')
    parts = raw.split('/')
    if any(not _SEGMENT.fullmatch(p) or p.endswith('.') or p.split('.')[0].upper() in _RESERVED for p in parts):
        raise ProductionError('unsafe output directory')
    return parts


def _ensure_dir(p, create):
    s = _entry(p)
    if s is None and create:
        try:
            p.mkdir()
        except FileExistsError:
            pass
        s = p.lstat()
    if s is not None and not _directory(s):
        raise ProductionError('unsafe directory: ' + p.name)


def output_directory(root, raw, *, create=False):
    """Walk relative portable segments; never follow observed links/reparse points."""
    root = Path(root)
    if not root.is_absolute() or not _directory(root.lstat()) or root.resolve(strict=True) != root:
        raise ProductionError('unsafe workspace anchor')
    current = root
    for part in _parts(raw):
        current = current / part
        _ensure_dir(current, create)
    if not current.resolve().is_relative_to(root):
        raise ProductionError('unsafe output directory')
    return current


def safe_directory(root, raw):
    try:
        output_directory(root, raw)
        return True
    except (OSError, RuntimeError, ValueError, TypeError):
        return False


def run_directory(root, raw, run_id):
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ProductionError('invalid run identity')
    out = output_directory(root, raw, create=True)
    run = out / ('run-' + run_id)
    _ensure_dir(run, True)
    return out, run


def _lock_fd(fd, host):
    if host == 'linux':
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif host == 'win32':
        import msvcrt
        # Lock one byte at offset zero. Windows permits locks past EOF; preserve
        # existing zero-length lock files. Never truncate or delete lock files.
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        raise ProductionError('unsupported workspace locking platform')


@contextmanager
def run_lock(run):
    """Nonblocking exclusive OS lock, held for the lifetime of the descriptor."""
    run = Path(run)
    _ensure_dir(run, False)
    if not run.is_dir():
        raise ProductionError('missing run directory')
    lock = run / '.lock'
    check_file(lock)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    fd = os.open(lock, flags, 0o600)
    try:
        # Check the opened object and its current name, before and after locking.
        def verify():
            opened = os.fstat(fd)
            named = check_file(lock)
            if not _regular(opened) or named is None or not os.path.samestat(opened, named):
                raise ProductionError('unsafe lock identity')
        verify()
        try:
            _lock_fd(fd, sys.platform)
        except OSError as exc:
            busy = {errno.EACCES, errno.EAGAIN, errno.EDEADLK} if sys.platform == 'win32' else {errno.EAGAIN, errno.EWOULDBLOCK}
            if exc.errno in busy:
                raise ProductionError('run already locked or lock unavailable') from exc
            raise ProductionError('workspace lock failed') from exc
        verify()
        yield
    finally:
        # Closing the descriptor releases both OS lock types, including process exit.
        os.close(fd)


def replace_file(source, destination):
    if check_file(source) is None:
        raise ProductionError('missing replacement source')
    check_file(destination)
    os.replace(source, destination)


def atomic_file(path, writer):
    check_file(path)
    fd, name = tempfile.mkstemp(prefix='.genvix-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(Path(name), path)
    finally:
        if os.path.lexists(name):
            os.unlink(name)
