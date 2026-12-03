"""Current-user Windows DPAPI secrets, bound to an API endpoint/provider."""
import ctypes
from ctypes import wintypes
import hashlib
import json
import sys
from pathlib import Path


def _crypt(value: bytes, *, decrypt=False) -> bytes:
    if sys.platform != 'win32':
        raise ValueError('Encrypted credential storage requires Windows')

    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]

    buffer = ctypes.create_string_buffer(value)
    source = Blob(len(value), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    destination = Blob()
    crypt = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    crypt.CryptProtectData.argtypes = [ctypes.POINTER(Blob), wintypes.LPCWSTR, ctypes.POINTER(Blob),
                                      ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    crypt.CryptProtectData.restype = wintypes.BOOL
    crypt.CryptUnprotectData.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.POINTER(Blob),
                                        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    crypt.CryptUnprotectData.restype = wintypes.BOOL
    # CRYPTPROTECT_UI_FORBIDDEN; deliberately no LOCAL_MACHINE flag.
    if decrypt:
        ok = crypt.CryptUnprotectData(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(destination))
    else:
        ok = crypt.CryptProtectData(ctypes.byref(source), 'QCal model API key', None, None, None, 1, ctypes.byref(destination))
    if not ok:
        raise ValueError('Windows credential encryption/decryption failed for the current user')
    try:
        return ctypes.string_at(destination.data, destination.size)
    finally:
        kernel.LocalFree(ctypes.cast(destination.data, ctypes.c_void_p))


def credential_path(settings, home):
    identity = settings.api_provider + '\n' + settings.base_url.rstrip('/')
    return Path(home)/'credentials'/('api-'+hashlib.sha256(identity.encode()).hexdigest()+'.dpapi')


def save_api_key(settings, home, key):
    if not isinstance(key, str) or not key.strip() or any(ord(c)<32 for c in key):
        raise ValueError('API key must be nonempty and contain no control characters')
    content = json.dumps(dict(provider=settings.api_provider, endpoint=settings.base_url.rstrip('/'), key=key)).encode()
    encrypted = _crypt(content)
    path = credential_path(settings, home)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(encrypted)
    temporary.replace(path)


def load_api_key(settings, home):
    path = credential_path(settings, home)
    if not path.is_file():
        return None
    content = json.loads(_crypt(path.read_bytes(), decrypt=True).decode())
    if content.get('provider') != settings.api_provider or content.get('endpoint') != settings.base_url.rstrip('/'):
        raise ValueError('Stored credential endpoint mismatch')
    key = content.get('key')
    if not isinstance(key, str) or not key.strip():
        raise ValueError('Invalid encrypted credential')
    return key


def forget_api_key(settings, home):
    credential_path(settings, home).unlink(missing_ok=True)
