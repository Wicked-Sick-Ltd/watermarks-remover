"""Node launcher: the Python interpreter is spawned in argv form, not a shell."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "hooks" / "run_hook.js"

pytestmark = [
    pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed"),
    # The stub is an extensionless POSIX shebang. Windows runs `py` / `python`
    # before `python3`, so the stub never intercepts the spawn and the real
    # hook treats the metacharacter argument as an argparse error.
    pytest.mark.skipif(
        os.name == "nt",
        reason="POSIX interpreter stub; Windows resolves py/python first",
    ),
]


def test_run_hook_forwards_argv_without_a_shell(tmp_path):
    """A shell metacharacter in an argument must stay one argv element.

    ``run_hook.js`` picks ``python3`` / ``python`` / ``py`` from a fixed table
    and forwards the launcher's own arguments to ``hook_written_file.py``.
    ``shell: true`` would expand ``$(touch ...)`` before Python starts.
    """
    recorded = tmp_path / "argv.txt"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "python3"
    wrapper.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os
            import sys

            with open(os.environ["RECORD"], "a", encoding="utf-8") as fh:
                fh.write(repr(sys.argv) + "\\n")
            raise SystemExit(0)
            """
        )
    )
    wrapper.chmod(0o755)
    marker = tmp_path / "pwned"
    payload_arg = f"$(touch {marker})"
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(bin_dir), env.get("PATH", "")))
    env["RECORD"] = str(recorded)

    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, str(LAUNCHER), payload_arg],
        input=b"",
        capture_output=True,
        env=env,
        cwd=tmp_path,
        check=False,
        timeout=15,
    )

    assert result.returncode == 0, result.stderr.decode()
    assert not marker.exists()
    launches = [
        ast.literal_eval(line)
        for line in recorded.read_text(encoding="utf-8").splitlines()
        if "hook_written_file.py" in line
    ]
    assert launches, recorded.read_text(encoding="utf-8")
    argv = launches[-1]
    assert any(str(part).endswith("hook_written_file.py") for part in argv)
    assert payload_arg in argv
    assert "-c" not in argv
