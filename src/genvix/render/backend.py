"""Explicit native window selection; availability is not qualification."""
import platform
import sys


class RenderError(ValueError):
    pass


_BACKENDS = {'egl': ('linux', 'vtkEGLRenderWindow'),
             'win32': ('win32', 'vtkWin32OpenGLRenderWindow')}


def _host():
    return sys.platform, platform.machine().lower()


def backend_capabilities():
    """Inspect class availability without creating a native window or GL context."""
    os_name, machine = _host()
    import vtk
    rows = []
    for name, (host, cls) in _BACKENDS.items():
        compatible = host == os_name and machine in ('x86_64', 'amd64')
        available = callable(getattr(vtk, cls, None))
        rows.append({'id': name, 'class': cls, 'host_compatible': compatible,
                     'class_available': available, 'selectable': compatible and available,
                     'qualification': 'tested_linux_egl_environment_only' if name == 'egl' else 'experimental_windows_production_unqualified',
                     'production_enabled': compatible and available,
                     'production_requires_explicit_backend': name == 'win32',
                     'production_context_qualified_by_discovery': False})
    return {'platform': os_name, 'architecture': machine, 'backends': rows,
            'automatic_backend': 'egl' if os_name == 'linux' and machine in ('x86_64', 'amd64') else None,
            'context_probed': False, 'fallback_enabled': False}


def select_backend(request='auto', *, production=False):
    if not isinstance(request, str) or request not in ('auto', *_BACKENDS):
        raise RenderError('unsupported render backend identifier')
    os_name, machine = _host()
    if machine not in ('x86_64', 'amd64'):
        raise RenderError('unsupported render architecture')
    if request == 'auto':
        if os_name != 'linux':
            raise RenderError('automatic backend selection is available only on Linux x64; Windows requires explicit win32 opt-in')
        request = 'egl'
    host, cls = _BACKENDS[request]
    if host != os_name:
        raise RenderError('requested render backend incompatible with host')
    import vtk
    if not callable(getattr(vtk, cls, None)):
        raise RenderError('requested native VTK backend class unavailable: ' + cls)
    return request, cls


def create_window(request='auto'):
    """Create exactly the selected class. Never use VTK's generic factory."""
    _, cls = select_backend(request)
    import vtk
    try:
        win = getattr(vtk, cls)()
    except (RuntimeError, TypeError, OSError) as exc:
        raise RenderError('native window creation failed: ' + cls) from exc
    try:
        verify_window(win, cls)
    except Exception:
        win.Finalize()
        raise
    return win, cls


def verify_window(win, expected):
    if win.GetClassName() != expected:
        raise RenderError('native render backend mismatch; fallback prohibited')
