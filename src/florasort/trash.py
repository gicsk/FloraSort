"""Send one file to the Windows Recycle Bin.

`can_recycle(path)` says beforehand whether Windows would really keep the file: on network drives,
USB sticks, volumes whose bin is switched off, and for long paths the shell deletes for good without
asking. The caller must not use `recycle` there (mover.delete_photo keeps the photo in a subfolder).
"""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes

DRIVE_FIXED = 3
_MAX_SHELL_PATH = 259                 # SHFileOperation does not take longer paths (nor \\?\)
_FO_DELETE = 3
# ALLOWUNDO | NOCONFIRMATION | SILENT | NOERRORUI | NO_CONNECTED_ELEMENTS | WANTNUKEWARNING: should
# Windows still have to destroy the file (a bin that is too small), it asks the user first
_FLAGS = 0x40 | 0x10 | 0x4 | 0x400 | 0x2000 | 0x4000
# results of SHFileOperation that are not Win32 codes, as the nearest one (32 / 5 are worth a retry)
_SHELL_ERRORS = {0x78: 5, 0x7C: 3, 0x75: 1223}
_BIN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Explorer\BitBucket\Volume"
_POLICY_KEY = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"


class _FileOp(ctypes.Structure):
    _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", ctypes.c_void_p),
                ("pTo", ctypes.c_void_p), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]


def _dword(key: str, name: str) -> int:
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            return int(winreg.QueryValueEx(k, name)[0])
    except (OSError, TypeError, ValueError):
        return 0


def can_recycle(path: str) -> bool:
    """True when the drive of `path` has a Recycle Bin that is switched on and takes this path."""
    path = os.path.abspath(path)
    if os.name != "nt" or len(path) > _MAX_SHELL_PATH or path.startswith("\\\\"):
        return False
    k32 = ctypes.windll.kernel32
    root = ctypes.create_unicode_buffer(300)
    if not k32.GetVolumePathNameW(path, root, 300) or k32.GetDriveTypeW(root) != DRIVE_FIXED:
        return False
    if _dword(_POLICY_KEY, "NoRecycleFiles"):
        return False
    volume = ctypes.create_unicode_buffer(100)
    if k32.GetVolumeNameForVolumeMountPointW(root, volume, 100):      # \\?\Volume{guid}\
        guid = volume.value[volume.value.find("{"):].rstrip("\\")
        if _dword(f"{_BIN_KEY}\\{guid}", "NukeOnDelete"):
            return False
    return True


def recycle(path: str) -> None:
    """Move a file to the Recycle Bin; OSError (with .winerror) when it is still there afterwards."""
    path = os.path.abspath(path)
    names = ctypes.create_unicode_buffer(path + "\0")                 # a list, ended by an empty name
    op = _FileOp(wFunc=_FO_DELETE, pFrom=ctypes.addressof(names), fFlags=_FLAGS)
    ole32 = ctypes.windll.ole32
    com = ole32.CoInitializeEx(None, 2) in (0, 1)                     # shell extensions (OneDrive) need COM
    try:
        fn = ctypes.windll.shell32.SHFileOperationW
        fn.argtypes, fn.restype = [ctypes.POINTER(_FileOp)], ctypes.c_int
        code = fn(ctypes.byref(op))
    finally:
        if com:
            ole32.CoUninitialize()
    if code or op.fAnyOperationsAborted or os.path.exists(path):
        code = _SHELL_ERRORS.get(code, code) or (1223 if op.fAnyOperationsAborted else 5)
        raise OSError(0, ctypes.FormatError(code).strip() or f"错误 {code:#x}", path, code)
