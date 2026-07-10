"""Job-dir I/O helpers shared by every aiworker stage.

Lifted from the photogrammetry worker's runner utilities (jwrite / sh /
StageError) so this package never imports that module — the two pipelines
stay decoupled by construction (enforced by tests/test_import_hygiene.py).
"""
import json
import os
import shlex
import subprocess
from pathlib import Path


class StageError(Exception):
    """Stage failure: A-code (A1xx-A5xx) + capture-language user message."""

    def __init__(self, code: str, user_message: str, dev: str = "", transient: bool = False):
        super().__init__(f"{code}: {user_message}")
        self.code = code
        self.user_message = user_message
        self.dev = dev
        self.transient = transient


def jwrite(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def jread(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sh(log_path: Path, cmd, cwd=None) -> None:
    """Run a subprocess, streaming output to the stage log (log discipline:
    one logs/{Stage}.log per stage, command echoed, tail quoted on failure).
    Prefer an argv list so upload filenames are never interpreted by a shell."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    display = shlex.join(str(x) for x in cmd) if not isinstance(cmd, str) else cmd
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n$ {display}\n")
        lf.flush()
        p = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd,
                           stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = "".join(log_path.read_text(encoding="utf-8", errors="replace")
                       .splitlines(keepends=True)[-30:])
        raise RuntimeError(
            f"command failed (rc={p.returncode}): {display}\n--- log tail ---\n{tail}")
