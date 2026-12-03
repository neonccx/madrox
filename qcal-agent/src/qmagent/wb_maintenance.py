"""Maintenance copies and offline test evidence, never a production apply tool.

Paths passed to read/write/test are POSIX-style paths relative to ``source``.
Failures are JSON-safe ``ok=False`` dictionaries. A copy is an accidental-use
boundary, NOT a security sandbox: Python tests are executable code with the
current user's OS privileges. Do not run untrusted tests. Python audit/socket
guards prevent common accidental writes and connections, but cannot contain
malicious code, native libraries, or direct filesystem/device access.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import tomllib


_PREFIXES = (
    "qcal-agent/src", "qcal-agent/tests", "qcal-control/src",
    "qcal-control/tests", "qcal-web/frontend", "qcal-web/tests",
)
_PACKAGES = ("qcal-agent", "qcal-control", "qcal-web")
_EXTENSIONS = {".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
               ".css", ".scss", ".html", ".vue", ".svelte"}
_EXCLUDED = {
    "data", "dataset", "datasets", "runtime", "venv", "node_modules",
    "__pycache__", "dist", "build", "config", "configs", "credentials",
    "secrets", "logs", "outputs", "results", "artifacts", "cache",
}
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{number}" for number in range(10)),
             *(f"lpt{number}" for number in range(10))}
_SECRET_NAME = re.compile(r"(?:^|[_-])(?:credentials?|secrets?|passwords?|api[_-]?keys?|private[_-]?keys?|tokens?)(?:$|[_-])", re.I)
_SECRET_ASSIGNMENT = re.compile(
    r"(?im)(?P<name>[\w-]*(?:api[_-]?key|access[_-]?key|token|password|secret|authorization|credential)[\w-]*)"
    r"[\"']?(?:\s*:\s*(?:str|bytes)(?:\s*\|\s*None)?)?\s*[:=]\s*"
    r"(?P<quote>[\"'])(?P<value>[^\"'\r\n]+)(?P=quote)"
)
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(?:sk-[a-z0-9_-]{8,}|AKIA[A-Z0-9]{16}|Bearer\s+[a-z0-9_.~+/-]{8,})"),
    re.compile(r"-----BEGIN (?:[A-Z ]*PRIVATE KEY)-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"),
)
_METADATA = "[tool.pytest.ini_options]\n"
_RUNNER = r'''
import json
import os
import runpy
import socket
import _socket
import sys
import types
from pathlib import Path

settings = json.loads(sys.argv[1])
writable_roots = [Path(value).resolve() for value in settings["writable_roots"]]
write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND | getattr(os, "O_TEMPORARY", 0)

def confined(path):
    if isinstance(path, int) or path is None:
        raise PermissionError("maintenance runner blocks descriptor mutations")
    try:
        resolved = Path(os.fsdecode(path)).resolve()
    except (OSError, ValueError, RuntimeError) as error:
        raise PermissionError("maintenance runner cannot confine mutation") from error
    if not any(resolved.is_relative_to(root) for root in writable_roots):
        raise PermissionError("maintenance runner blocks writes outside copy and current run")

def no_dir_fd(descriptor):
    if descriptor not in (None, -1):
        raise PermissionError("maintenance runner blocks relative directory descriptors")

original_open = os.open

def guarded_open(path, flags, mode=0o777, *, dir_fd=None):
    no_dir_fd(dir_fd)
    return original_open(path, flags, mode)

os.open = guarded_open

def blocked(*args, **kwargs):
    raise PermissionError("maintenance runner blocks network and child processes")

def audit(event, args):
    if event.startswith("socket.") or event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.exec", "os.spawn"}:
        blocked()
    if event == "open":
        path, mode, flags = args
        if (mode and any(letter in mode for letter in "wax+")) or flags & write_flags:
            if not isinstance(path, int):
                confined(path)
    elif event in {"os.rename", "os.link"}:
        confined(args[0])
        confined(args[1])
        for descriptor in args[2:]:
            no_dir_fd(descriptor)
    elif event == "os.symlink":
        destination = Path(os.fsdecode(args[1]))
        confined(destination)
        source = Path(os.fsdecode(args[0]))
        confined(source if source.is_absolute() else destination.parent / source)
        no_dir_fd(args[2])
    elif event in {"os.mkdir", "os.chmod", "os.chown", "os.utime", "os.remove", "os.rmdir", "os.truncate", "os.chflags", "os.setxattr", "os.removexattr"}:
        confined(args[0])
        descriptor_index = {"os.mkdir": 2, "os.chmod": 2, "os.chown": 3, "os.utime": 3, "os.remove": 1, "os.rmdir": 1}.get(event)
        if descriptor_index is not None and len(args) > descriptor_index:
            no_dir_fd(args[descriptor_index])

sys.addaudithook(audit)

class OfflineSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        blocked()

socket.socket = OfflineSocket
_socket.socket = OfflineSocket
for module in (socket, _socket):
    for name in ("create_connection", "create_server", "socketpair", "fromfd", "getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo"):
        if hasattr(module, name):
            setattr(module, name, blocked)

sys.path[:0] = settings["src"] + settings["dependencies"]
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
evidence = {"collected": 0, "passed": 0, "failed": 0, "skipped": 0, "exitstatus": None}
plugin = types.ModuleType("_wb_evidence")
plugin.__doc__ = "PYTEST_DONT_REWRITE"

def pytest_runtest_logreport(report):
    if report.failed:
        evidence["failed"] += 1
    elif report.skipped:
        evidence["skipped"] += 1
    elif report.when == "call" and report.passed:
        evidence["passed"] += 1

def pytest_sessionfinish(session, exitstatus):
    evidence["collected"] = session.testscollected
    evidence["exitstatus"] = int(exitstatus)
    Path(settings["report"]).write_text(json.dumps(evidence), encoding="utf-8")

plugin.pytest_runtest_logreport = pytest_runtest_logreport
plugin.pytest_sessionfinish = pytest_sessionfinish
sys.modules[plugin.__name__] = plugin
sys.argv = ["pytest"] + settings["args"]
runpy.run_module("pytest", run_name="__main__", alter_sys=True)
'''


class _Rejected(ValueError):
    pass


def _redact(content: str) -> str:
    def assignment(match: re.Match) -> str:
        name = match["name"].lower()
        if name in {"max_tokens", "max_output_tokens", "max_completion_tokens", "token_count", "token_type", "token_source"}:
            return match.group()
        if name == "credentials" and match["value"] in {"same-origin", "include", "omit"}:
            return match.group()
        return "[REDACTED]"

    content = _SECRET_ASSIGNMENT.sub(assignment, content)
    for pattern in _SECRET_PATTERNS:
        content = pattern.sub("[REDACTED]", content)
    return content


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _check_credential_code(relative: str, content: str) -> None:
    if not _SECRET_NAME.search(Path(relative).stem):
        return
    try:
        tree = ast.parse(content)
    except SyntaxError as error:
        raise _Rejected("credential_file") from error
    if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in tree.body):
        raise _Rejected("credential_file")


def _display(relative: str, content: bytes) -> str:
    text = content.decode("utf-8")
    try:
        if content:
            _check_credential_code(relative, text)
    except _Rejected:
        return "[REDACTED credential data]\n"
    return _redact(text)


def _check_chain(path: Path) -> None:
    for current in reversed((path, *path.parents)):
        try:
            details = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(details.st_mode) or getattr(details, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise _Rejected("links_not_allowed")
        if stat.S_ISREG(details.st_mode) and details.st_nlink > 1:
            raise _Rejected("hardlinks_not_allowed")


def _parts(relative: str) -> tuple[str, ...]:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise _Rejected("invalid_relative_path")
    if PurePosixPath(relative).is_absolute() or PureWindowsPath(relative).drive:
        raise _Rejected("invalid_relative_path")
    parts = relative.split("/")
    for part in parts:
        if (not part or part in {".", ".."} or part.startswith(".")
                or part.endswith((".", " ")) or any(ord(char) < 32 or char in '<>:"|?*' for char in part)
                or part.split(".")[0].lower() in _RESERVED):
            raise _Rejected("invalid_relative_path")
    return tuple(parts)


def _allowed(relative: str) -> bool:
    parts = _parts(relative)
    if len(parts) == 2 and parts[0] in _PACKAGES and parts[1] == "pyproject.toml":
        return True
    return (any(relative.startswith(prefix + "/") for prefix in _PREFIXES)
            and not any(part.lower() in _EXCLUDED for part in parts[2:-1])
            and (not _SECRET_NAME.search(Path(parts[-1]).stem) or Path(parts[-1]).suffix in {".py", ".pyi"})
            and Path(parts[-1]).suffix in _EXTENSIONS)


def _failure(error: Exception) -> dict:
    reason = str(error) if isinstance(error, _Rejected) else "filesystem_error"
    return {"ok": False, "error": reason}


class MaintenanceWorkspace:
    """Persist an allowlisted copy with immutable SHA-256 baselines.

    ``create`` never refreshes an existing copy from production and refuses a
    modified or unmanaged copy. New code files may be written within the six
    allowed prefixes. Minimal pyproject metadata replaces production settings.
    Secret-like literal assignments are conservatively excluded/rejected;
    redaction is best effort, not a general secret detector. Initial creation
    reports filtered code in ``skipped_files`` (bounded to 200 entries) and
    ``skipped_count`` so callers can explain incomplete copies.
    Credential-named Python provider modules containing functions/classes are
    retained when they pass the literal-secret filter; credential data files
    remain excluded. This preserves ordinary imports of provider code.
    """

    MAX_FILE_BYTES = 1024 * 1024
    MAX_COPY_BYTES = 64 * 1024 * 1024
    MAX_FILES = 10000
    MAX_DIFF_CHARS = 65536
    MAX_FILE_DIFF_CHARS = 12000
    MAX_DIFF_FILES = 200
    TEST_TIMEOUT_SECONDS = 60
    MAX_OUTPUT_BYTES = 65536
    MAX_TEST_PATHS = 100

    def __init__(self, project_root: Path, workspace_root: Path):
        self.project_root = Path(os.path.abspath(project_root))
        self.workspace_root = Path(os.path.abspath(workspace_root))
        self.source_root = self.workspace_root / "source"
        self._state = self.workspace_root / ".maintenance"

    def _roots(self) -> None:
        _check_chain(self.project_root)
        _check_chain(self.workspace_root)
        _check_chain(self.source_root)
        _check_chain(self._state)
        project = self.project_root.resolve()
        workspace = self.workspace_root.resolve()
        if (project.is_relative_to(workspace)
                or any(workspace.is_relative_to(project / package) for package in _PACKAGES)):
            raise _Rejected("overlapping_roots")
        if not project.is_dir():
            raise _Rejected("project_missing")

    def _path(self, relative: str, root: Path | None = None) -> Path:
        if not _allowed(relative):
            raise _Rejected("path_not_allowed")
        root = self.source_root if root is None else root
        target = root.joinpath(*_parts(relative))
        _check_chain(target)
        if not target.resolve().is_relative_to(root.resolve()):
            raise _Rejected("path_outside_copy")
        return target

    def _bytes(self, target: Path) -> bytes:
        _check_chain(target)
        if not target.is_file() or target.stat().st_size > self.MAX_FILE_BYTES:
            raise _Rejected("file_missing_or_too_large")
        with target.open("rb") as stream:
            content = stream.read(self.MAX_FILE_BYTES + 1)
        if len(content) > self.MAX_FILE_BYTES or b"\0" in content:
            raise _Rejected("file_too_large_or_binary")
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise _Rejected("file_not_utf8") from error
        return content

    def _inventory(self, root: Path, strict: bool, prefix: str = "") -> dict[str, Path]:
        found = {}
        pending = [root]
        while pending:
            directory = pending.pop()
            _check_chain(directory)
            with os.scandir(directory) as entries:
                for entry in entries:
                    target = Path(entry.path)
                    relative = target.relative_to(root).as_posix()
                    try:
                        _check_chain(target)
                        _parts(relative)
                    except _Rejected:
                        if strict:
                            raise
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name.lower() in _EXCLUDED:
                            continue
                        pending.append(target)
                    elif entry.is_file(follow_symlinks=False):
                        if _allowed(prefix + relative):
                            found[relative] = target
                            if len(found) > self.MAX_FILES:
                                raise _Rejected("too_many_files")
        return found

    def _manifest(self) -> dict[str, str]:
        self._roots()
        manifest_path = self._state / "manifest.json"
        _check_chain(manifest_path)
        if not manifest_path.is_file() or not self.source_root.is_dir():
            raise _Rejected("workspace_not_created")
        if manifest_path.stat().st_size > 4 * 1024 * 1024:
            raise _Rejected("invalid_baseline")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["version"] != 1 or manifest["project_root"] != str(self.project_root.resolve()):
                raise _Rejected("invalid_baseline")
            files = manifest["files"]
            if not isinstance(files, dict) or len(files) > self.MAX_FILES:
                raise _Rejected("invalid_baseline")
            for relative, digest in files.items():
                target = self._path(relative, self._state / "baseline")
                if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest) or _sha(self._bytes(target)) != digest:
                    raise _Rejected("invalid_baseline")
            return files
        except (KeyError, TypeError, ValueError) as error:
            raise _Rejected("invalid_baseline") from error

    def create(self) -> dict:
        """Copy safe UTF-8 code; reuse only an unchanged, managed workspace."""
        try:
            self._roots()
            if self.source_root.exists() or self._state.exists():
                baseline = self._manifest()
                current = self._inventory(self.source_root, strict=True)
                if current.keys() != baseline.keys() or any(_sha(self._bytes(path)) != baseline[relative] for relative, path in current.items()):
                    raise _Rejected("workspace_modified")
                return {"ok": True, "reused": True, "source_root": str(self.source_root), "files": len(baseline)}
            candidates = {}
            for prefix in _PREFIXES:
                production = self.project_root / prefix
                try:
                    _check_chain(production)
                except _Rejected:
                    continue
                if production.is_dir():
                    for relative, target in self._inventory(production, strict=False, prefix=prefix + "/").items():
                        candidates[prefix + "/" + relative] = target
            files = {}
            skipped_files = []
            skipped_count = 0
            total_bytes = 0
            self.source_root.mkdir(parents=True)
            for relative, original in sorted(candidates.items()):
                try:
                    content = self._bytes(original)
                    _check_credential_code(relative, content.decode("utf-8"))
                    if _redact(content.decode("utf-8")) != content.decode("utf-8"):
                        raise _Rejected("secret_content")
                except _Rejected as error:
                    skipped_count += 1
                    if len(skipped_files) < 200:
                        skipped_files.append({"path": relative, "reason": str(error)})
                    continue
                total_bytes += len(content)
                if total_bytes > self.MAX_COPY_BYTES or len(files) >= self.MAX_FILES:
                    raise _Rejected("copy_limit_exceeded")
                target = self._path(relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                baseline = self._path(relative, self._state / "baseline")
                baseline.parent.mkdir(parents=True, exist_ok=True)
                baseline.write_bytes(content)
                files[relative] = _sha(content)
            for package in _PACKAGES:
                original = self.project_root / package / "pyproject.toml"
                try:
                    _check_chain(original)
                except _Rejected:
                    continue
                if original.is_file():
                    relative = package + "/pyproject.toml"
                    for root in (self.source_root, self._state / "baseline"):
                        target = self._path(relative, root)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(_METADATA, encoding="utf-8", newline="\n")
                    files[relative] = _sha(_METADATA.encode())
            self._state.mkdir(parents=True, exist_ok=True)
            manifest = {"version": 1, "project_root": str(self.project_root.resolve()), "files": files}
            (self._state / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            return {"ok": True, "reused": False, "source_root": str(self.source_root), "files": len(files),
                    "skipped_files": skipped_files, "skipped_count": skipped_count}
        except (OSError, _Rejected) as error:
            return _failure(error)

    def read(self, path: str) -> dict:
        """Read bounded copied code, redacting recognizable secret literals."""
        try:
            self._manifest()
            content = self._bytes(self._path(path))
            text = content.decode("utf-8")
            _check_credential_code(path, text)
            return {"ok": True, "path": path, "content": _redact(text), "sha256": _sha(content), "redacted": _redact(text) != text}
        except (OSError, _Rejected) as error:
            return _failure(error)

    def write(self, path: str, content: str) -> dict:
        """Write only copied/new code, rejecting binary, oversized or secret text."""
        try:
            self._manifest()
            target = self._path(path)
            if not isinstance(content, str):
                raise _Rejected("content_must_be_text")
            try:
                encoded = content.encode("utf-8")
            except UnicodeEncodeError as error:
                raise _Rejected("content_not_utf8") from error
            if len(encoded) > self.MAX_FILE_BYTES or "\0" in content:
                raise _Rejected("content_too_large_or_binary")
            _check_credential_code(path, content)
            if _redact(content) != content:
                raise _Rejected("secret_content_rejected")
            target.parent.mkdir(parents=True, exist_ok=True)
            _check_chain(target)
            target.write_bytes(encoded)
            return {"ok": True, "path": path, "sha256": _sha(encoded), "bytes": len(encoded)}
        except (OSError, _Rejected) as error:
            return _failure(error)

    def diff(self) -> dict:
        """Return bounded redacted unified diffs and original/current SHA-256."""
        try:
            baseline = self._manifest()
            current = self._inventory(self.source_root, strict=True)
            files = []
            remaining = self.MAX_DIFF_CHARS
            truncated = False
            changed_count = 0
            for relative in sorted(baseline.keys() | current.keys()):
                before = self._bytes(self._path(relative, self._state / "baseline")) if relative in baseline else b""
                after = self._bytes(current[relative]) if relative in current else b""
                if relative in baseline and relative in current and _sha(after) == baseline[relative]:
                    continue
                changed_count += 1
                if len(files) >= self.MAX_DIFF_FILES:
                    truncated = True
                    continue
                lines = difflib.unified_diff(
                    _display(relative, before).splitlines(keepends=True),
                    _display(relative, after).splitlines(keepends=True),
                    fromfile="a/" + relative, tofile="b/" + relative,
                )
                limit = min(remaining, self.MAX_FILE_DIFF_CHARS)
                chunks = []
                used = 0
                file_truncated = False
                for line in lines:
                    chunks.append(line[:max(0, limit - used)])
                    used += len(line)
                    if used > limit:
                        file_truncated = True
                        break
                patch = "".join(chunks)
                remaining -= len(patch)
                truncated |= file_truncated
                files.append({"path": relative, "status": "added" if relative not in baseline else "deleted" if relative not in current else "modified",
                              "baseline_sha256": baseline.get(relative),
                              "sha256": _sha(after) if relative in current else None,
                              "diff": patch, "truncated": file_truncated})
            return {"ok": True, "files": files, "changed_count": changed_count, "truncated": truncated}
        except (OSError, _Rejected) as error:
            return _failure(error)

    def test(self, paths: list[str]) -> dict:
        """Run explicit copied test_*.py files; never infer a default suite.

        The interpreter uses -I -S to skip environment paths, sitecustomize,
        user packages and editable-install .pth hooks. Only copied src paths
        and the interpreter's dependency directories are added by bootstrap.
        A pre-import audit hook confines Python filesystem mutations to source
        and the current run directory, including resolved symlink targets.
        Descriptor-based metadata mutations and dir_fd operations fail closed.
        Pytest runs through its ``python -m pytest`` entry point with importlib
        imports, an empty forced config, no conftest and no plugin autoload.
        Returned evidence describes this copy/run only, not production safety.
        """
        started = time.monotonic()
        result = {
            "ok": False, "tests_passed": False, "returncode": None,
            "duration_seconds": 0.0, "output": "", "output_truncated": False,
            "timed_out": False, "network_blocked": True, "filesystem_guarded": True, "sandbox": False,
            "evidence": {},
        }
        try:
            baseline = self._manifest()
            if not isinstance(paths, list) or not paths or len(paths) > self.MAX_TEST_PATHS:
                raise _Rejected("explicit_test_paths_required")
            selected = {}
            for relative in paths:
                target = self._path(relative)
                parts = _parts(relative)
                if len(parts) < 3 or parts[1] != "tests" or not target.name.startswith("test_") or target.suffix != ".py":
                    raise _Rejected("explicit_test_paths_required")
                content = self._bytes(target)
                try:
                    tree = ast.parse(content.decode("utf-8"))
                except SyntaxError:
                    tree = None
                if tree and any(isinstance(node, ast.Name) and node.id == "pytest_plugins" for node in ast.walk(tree)):
                    raise _Rejected("pytest_plugins_not_allowed")
                selected[relative] = _sha(content)
            inventory = self._inventory(self.source_root, strict=True)
            self._collection_settings()
            source_hashes = {relative: _sha(self._bytes(target)) for relative, target in inventory.items()}
            run_parent = self._state / "runs"
            _check_chain(run_parent)
            run_parent.mkdir(exist_ok=True)
            run_dir = Path(tempfile.mkdtemp(prefix="pytest-", dir=run_parent))
            config_path = run_dir / "pytest.ini"
            config_path.write_text("[pytest]\n", encoding="utf-8")
            src = [str(self.source_root / prefix) for prefix in _PREFIXES if prefix.endswith("/src") and (self.source_root / prefix).is_dir()]
            args = [
                "-q", "--import-mode=importlib", "--noconftest", "-p", "no:cacheprovider",
                "-p", "_wb_evidence", "-c", str(config_path),
                "--rootdir", str(self.source_root), "--basetemp", str(run_dir / "tmp"),
                "-o", "addopts=", "-o", "pythonpath=",
                "-o", "log_file=" + str(run_dir / "pytest.log"), "--", *selected,
            ]
            settings = {
                "src": src, "dependencies": list(dict.fromkeys(
                    [sysconfig.get_path(name) for name in ("purelib", "platlib")]
                    + [sysconfig.get_path(name, vars={"base": sys.base_prefix, "platbase": sys.base_prefix}) for name in ("purelib", "platlib")]
                )),
                "report": str(run_dir / "evidence.json"), "args": args,
                "writable_roots": [str(self.source_root), str(run_dir)],
            }
            env = {name: os.environ[name] for name in ("SystemRoot", "WINDIR", "SYSTEMDRIVE") if name in os.environ}
            env.update({
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONPATH": os.pathsep.join(src),
                "PYTHONIOENCODING": "utf-8", "HOME": str(run_dir), "USERPROFILE": str(run_dir),
                "TEMP": str(run_dir), "TMP": str(run_dir), "TMPDIR": str(run_dir),
                "APPDATA": str(run_dir), "LOCALAPPDATA": str(run_dir),
                "MPLCONFIGDIR": str(run_dir), "XDG_CACHE_HOME": str(run_dir),
                "XDG_CONFIG_HOME": str(run_dir), "XDG_DATA_HOME": str(run_dir),
                "PATH": str(Path(sys.executable).parent),
            })
            output = bytearray()
            output_size = [0]

            def drain(stream):
                while True:
                    chunk = stream.read(8192)
                    if not chunk:
                        break
                    output_size[0] += len(chunk)
                    remaining = max(0, self.MAX_OUTPUT_BYTES - len(output))
                    output.extend(chunk[:remaining])

            with subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", _RUNNER, json.dumps(settings)],
                cwd=self.source_root, env=env, shell=False, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            ) as process:
                reader = threading.Thread(target=drain, args=(process.stdout,), daemon=True)
                reader.start()
                try:
                    process.wait(timeout=self.TEST_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    result["timed_out"] = True
                    process.kill()
                    process.wait()
                reader.join(timeout=2)
                result["returncode"] = process.returncode
            result["output_truncated"] = output_size[0] > self.MAX_OUTPUT_BYTES
            text = output.decode("utf-8", errors="replace")
            if result["output_truncated"]:
                text = text.rsplit("\n", 1)[0] if "\n" in text else ""
            result["output"] = _redact(text)
            report = {}
            report_path = run_dir / "evidence.json"
            if report_path.exists():
                try:
                    report = json.loads(self._bytes(report_path).decode("utf-8"))
                    if not isinstance(report, dict) or any(type(report.get(key)) is not int or report[key] < 0 for key in ("collected", "passed", "failed", "skipped", "exitstatus")):
                        report = {}
                except (ValueError, OSError, _Rejected):
                    report = {}
            result["evidence"] = {
                **report, "paths": list(selected), "sha256": selected,
                "source_sha256": _sha(json.dumps(source_hashes, sort_keys=True).encode()),
                "baseline_sha256": _sha(json.dumps(baseline, sort_keys=True).encode()),
                "command": [sys.executable, "-m", "pytest", *args],
                "bootstrap": "isolated interpreter; socket/child-process/filesystem guards before pytest import",
            }
            result["tests_passed"] = bool(
                result["returncode"] == 0 and not result["timed_out"]
                and report.get("exitstatus") == 0 and report.get("collected", 0) > 0
                and report.get("passed", 0) > 0 and report.get("failed", 0) == 0
            )
            result["ok"] = True
        except (OSError, _Rejected) as error:
            result.update(_failure(error))
        finally:
            result["duration_seconds"] = round(time.monotonic() - started, 6)
        return result

    def _collection_settings(self) -> None:
        for directory, subdirs, filenames in os.walk(self.source_root, followlinks=False):
            subdirs[:] = [name for name in subdirs if not name.startswith(".") and name.lower() not in _EXCLUDED]
            for name in filenames:
                target = Path(directory) / name
                _check_chain(target)
                if name.lower() in {"pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg", "pytest.toml", ".pytest.toml"}:
                    raise _Rejected("collection_settings_not_allowed")
                if name.lower() == "pyproject.toml":
                    try:
                        settings = tomllib.loads(self._bytes(target).decode("utf-8"))
                        pytest_settings = settings.get("tool", {}).get("pytest", {})
                        if pytest_settings not in ({}, {"ini_options": {}}):
                            raise _Rejected("collection_settings_not_allowed")
                    except (ValueError, AttributeError) as error:
                        raise _Rejected("collection_settings_not_allowed") from error
