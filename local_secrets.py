"""Protect Windows-local configuration values with the current user's DPAPI key."""
import base64
import ctypes
from ctypes import wintypes


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def _transform(data: bytes, *, protect: bool) -> bytes:
    buffer = ctypes.create_string_buffer(data)
    source = _Blob(len(data), ctypes.cast(buffer, ctypes.c_void_p))
    result = _Blob()
    api = ctypes.WinDLL("crypt32", use_last_error=True)
    operation = api.CryptProtectData if protect else api.CryptUnprotectData
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.data))


def protect_value(value: str) -> str:
    return "dpapi:" + base64.b64encode(_transform(value.encode(), protect=True)).decode("ascii")


def read_value(value: str) -> str:
    if not value.startswith("dpapi:"):
        return value
    encrypted = base64.b64decode(value[6:], validate=True)
    return _transform(encrypted, protect=False).decode()
