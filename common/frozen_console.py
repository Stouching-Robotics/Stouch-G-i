"""Diagnostics for the toolkit and replay Windows GUI executables."""
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback


_SHORT_PATH_CHILD = "_STOUCH_SHORT_PATH_CHILD"
# These native imports return WinError 206 above 250 UTF-16 units on Windows,
# even when the application manifest enables long paths for ordinary file I/O.
_NATIVE_PATH_LIMIT = 250


def _windows_short_path(path):
    import ctypes
    from ctypes import wintypes

    get_short = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
    get_short.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    get_short.restype = wintypes.DWORD
    prefix, unc_prefix = "\\\\?\\", "\\\\?\\UNC\\"
    if not path.startswith(prefix):
        path = unc_prefix + path[2:] if path.startswith("\\\\") else prefix + path
    size = get_short(path, None, 0)
    if not size:
        return None
    result = ctypes.create_unicode_buffer(size)
    length = get_short(path, result, size)
    if not 0 < length < size:
        return None
    alias = result.value
    return "\\\\" + alias[len(unc_prefix):] if alias.startswith(unc_prefix) else alias.removeprefix(prefix)


def _path_length(path):
    return len(str(path).encode("utf-16-le", errors="surrogatepass")) // 2


def _long_native_dependency(bundle):
    qpa = os.environ.get("QT_QPA_PLATFORM") or "windows"
    platform = qpa.split(";", 1)[0].split(":", 1)[0]
    plugins = bundle / "PySide6" / "plugins" / "platforms"
    numpy = bundle / "numpy"
    candidates = [
        plugins / f"q{platform}.dll",
        *numpy.glob("core/_multiarray_umath*.pyd"),
        *numpy.glob("_core/_multiarray_umath*.pyd"),
    ]
    return max((file for file in candidates
                if _path_length(file) > _NATIVE_PATH_LIMIT and file.is_file()),
               key=_path_length, default=None)


def _show_path_error(message):
    import ctypes

    ctypes.WinDLL("user32").MessageBoxW(
        None, message, "Stouch Toolkit · 安装路径过长 / Installation path too long", 0x10)


def _report_path_error(name, bundle, dependency, detail):
    root = Path(sys.executable).resolve().parent
    message = (
        "Windows 无法加载此安装中的依赖，因为路径过长，且无法通过 8.3 短路径启动。\n"
        "请将整个解压目录移至更短的位置，例如 C:\\Stouch\\User，然后重新启动。\n\n"
        "Windows cannot load a dependency because its path is too long, and the app could "
        "not start using an 8.3 short path. Move the entire extracted folder to a shorter "
        "location, such as C:\\Stouch\\User, and start it again.\n\n"
        f"原安装目录 / Original installation folder: {root}\n"
        f"依赖 / Dependency: {dependency.relative_to(bundle)}\n"
        f"依赖路径长度 / Dependency path length: {_path_length(dependency)} "
        f"(UTF-16; limit {_NATIVE_PATH_LIMIT})\n"
        f"详情 / Details: {detail}"
    )
    stream = _open_log(name + ".log")
    if stream is not None:
        with stream:
            print(f"{datetime.now().isoformat()} pid={os.getpid()}\n{message}", file=stream)
    # Explorer can open the console build in a transient terminal window too.
    if sys.stderr is None or sys.stderr.isatty():
        _show_path_error(message)
    else:
        print(message, file=sys.stderr)
    return 1


def _restart_via_short_path(name):
    if sys.platform != "win32":
        return None
    retried = os.environ.pop(_SHORT_PATH_CHILD, None)
    # The multiprocessing parent owns this exact PID and can terminate it.
    if "--multiprocessing-fork" in sys.argv[1:] or "-c" in sys.argv[1:2]:
        return None
    executable = Path(sys.executable)
    bundle = Path(sys._MEIPASS)
    dependency = _long_native_dependency(bundle)
    if dependency is None:
        return None
    if retried:
        return _report_path_error(name, bundle, dependency,
                                  "短路径重启后仍超限 / The path is still too long after restart.")
    try:
        alias = _windows_short_path(str(executable))
        if alias:
            alias_bundle = Path(alias).parent / bundle.relative_to(executable.parent)
            if _path_length(alias_bundle) < _path_length(bundle):
                still_long = _long_native_dependency(alias_bundle)
                if still_long is None:
                    env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1")
                    env[_SHORT_PATH_CHILD] = "1"
                    return subprocess.call([alias, *sys.argv[1:]], env=env)
                return _report_path_error(
                    name, bundle, dependency,
                    "短路径仍超限 / Short path still too long: "
                    f"{still_long} ({_path_length(still_long)} UTF-16)")
    except OSError as exc:
        return _report_path_error(name, bundle, dependency, str(exc))
    return _report_path_error(name, bundle, dependency,
                              "无可用的 8.3 目录别名 / No usable 8.3 directory alias.")


def _open_log(name):
    for directory in (Path(sys.executable).resolve().parent, Path(tempfile.gettempdir())):
        try:
            return (directory / name).open("a", encoding="utf-8", buffering=1)
        except OSError:
            continue
    return None


def run_windowed(main, name):
    if not getattr(sys, "frozen", False):
        return main()

    exit_code = _restart_via_short_path(name)
    if exit_code is not None:
        return exit_code

    if sys.stdout is None or sys.stderr is None:
        stream = _open_log(name + "_console.log") or open(os.devnull, "w")
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream

    previous_hook = sys.excepthook

    def write_exception(exc_type, exc_value, exc_tb):
        stream = _open_log(name + ".log")
        if stream is not None:
            with stream:
                print(f"{datetime.now().isoformat()} pid={os.getpid()}", file=stream)
                traceback.print_exception(exc_type, exc_value, exc_tb, file=stream)

    def hook(exc_type, exc_value, exc_tb):
        write_exception(exc_type, exc_value, exc_tb)
        previous_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = hook
    try:
        return main()
    except Exception:
        # The windowed bootloader can display an exception without running
        # sys.excepthook, including errors before a spawned worker starts.
        write_exception(*sys.exc_info())
        if "--multiprocessing-fork" in sys.argv:
            return 1
        raise
    finally:
        sys.excepthook = previous_hook
