"""Core deterministic I/O, hashing, and isolated subprocess execution utilities."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any, Dict, Iterable


class GateError(RuntimeError):
    """Raised when an engineering verification, provenance, or contract gate fails."""


def require(ok: Any, why: str) -> None:
    if not ok:
        raise GateError(why)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_identity(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def utc_stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clean_tool_env(extra_env: Dict[str, str] | None = None) -> Dict[str, str]:
    """Sanitized environment for deterministic EDA tool execution (strips API secrets & Python site leaks)."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(tok in k.upper() for tok in ("KEY", "TOKEN", "SECRET", "PASSWORD"))
    }
    for key in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    env.update(
        PATH="/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", ""),
        QT_QPA_PLATFORM="offscreen",
        LC_ALL="C",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if extra_env:
        env.update(extra_env)
    return env


def run_job(
    argv: Iterable[Any],
    cwd: str | Path,
    log: str | Path,
    timeout: int = 300,
    env: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    """Run a tool inside its own process group so timeouts kill all child processes cleanly."""
    log_path = Path(log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    timed_out = False
    cmd_list = [str(x) for x in argv]
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            cmd_list,
            cwd=str(cwd),
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env or clean_tool_env(),
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = None
    return {
        "argv": cmd_list,
        "exit_code": rc,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - start, 3),
        "log": str(log_path),
        "log_sha256": sha256_file(log_path),
    }


def run_checked_job(
    argv: Iterable[Any],
    cwd: str | Path,
    log: str | Path,
    timeout: int = 300,
    evidence: str | None = None,
    env: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    result = run_job(argv, cwd, log, timeout=timeout, env=env)
    write_json(str(log) + ".job.json", result)
    require(result["exit_code"] == 0 and not result["timed_out"], f"tool failed: {log}")
    if evidence:
        text = Path(log).read_text(encoding="utf-8", errors="replace")
        require(evidence in text, f"positive evidence missing ({evidence!r}): {log}")
    return result


def files_manifest(paths: Iterable[str | Path]) -> Dict[str, str]:
    resolved = {Path(p).resolve() for p in paths if Path(p).is_file()}
    return {str(p): sha256_file(p) for p in sorted(resolved)}


def verify_manifest(manifest: Dict[str, str]) -> None:
    for path, expected_sha in manifest.items():
        require(Path(path).is_file() and sha256_file(path) == expected_sha, f"frozen file changed/missing: {path}")


def tcl_quote(path: str | Path) -> str:
    s = str(path)
    require(not any(c in s for c in "{}\n\r"), f"unsafe Tcl path: {s}")
    return "{" + s + "}"


def yosys_quote(path: str | Path) -> str:
    s = str(path)
    require(not any(c in s for c in '\n\r"\\'), f"unsupported Yosys path: {s}")
    return '"' + s + '"'
