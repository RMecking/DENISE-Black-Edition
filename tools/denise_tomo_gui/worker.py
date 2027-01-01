"""The command line of ``tools/denise_tomo``, ended when the program that started it dies.

    python -m tools.denise_tomo_gui.worker <process id of the starter> <command> <config.json>
"""

from __future__ import annotations

import os
import sys
import threading
import time


def _wait_for_end(pid: int) -> None:
    """Return when process ``pid`` has ended."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        handle = kernel32.OpenProcess(0x00100000, False, pid)          # SYNCHRONIZE
        if handle:
            kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        return
    while os.getppid() == pid:
        time.sleep(0.3)


def _watch(pid: int) -> None:
    _wait_for_end(pid)
    os._exit(9)


def main(argv: list[str]) -> int:
    threading.Thread(target=_watch, args=(int(argv[0]),), daemon=True).start()
    from tools.denise_tomo.cli import main as command
    return command(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
