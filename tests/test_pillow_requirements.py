"""Optional backends must use the patched Pillow release."""

from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "service" / "scripts"


def _pillow_pins(filename):
    lines = (SCRIPTS / filename).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.lower().startswith("pillow==")]


def _strip_unquoted_comment(line):
    in_single = False
    in_double = False
    for index, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            return line[:index]
    return line


def _pip_audit_commands(workflow):
    """Return each `python -m pip_audit` command with shell comments removed."""
    commands = []
    pending = None
    for raw in workflow.splitlines():
        code = _strip_unquoted_comment(raw).strip()
        if pending is None:
            if "python -m pip_audit" not in code:
                continue
            pending = ""
        if not code:
            continue
        continued = code.endswith("\\")
        piece = code[:-1].strip() if continued else code
        pending = f"{pending} {piece}".strip()
        if not continued:
            commands.append(pending)
            pending = None
    if pending:
        commands.append(pending)
    return commands


@pytest.mark.parametrize(
    "filename",
    [
        "requirements-synthid-scorer.txt",
        "requirements-ctrlregen.txt",
        "requirements-markllm.txt",
    ],
)
def test_pillow_security_pin(filename):
    assert _pillow_pins(filename) == ["Pillow==13.0.0"]


def test_pip_audit_command_parser_ignores_commented_flags():
    workflow = """
    # python -m pip_audit --ignore-vuln CVE-2026-137940
    python -m pip_audit -r requirements-dev.txt \\
      # --ignore-vuln CVE-2026-137940
      -r service/scripts/requirements-synthid-scorer.txt
    """
    assert _pip_audit_commands(workflow) == [
        "python -m pip_audit -r requirements-dev.txt "
        "-r service/scripts/requirements-synthid-scorer.txt"
    ]


def test_pip_audit_ignores_unfixed_pillow_cve_only_while_unpatched():
    """The scorer pin is what CI audits. Ignore CVE-2026-137940 only while it is 13.0.0.

    On 2026-12-28, pillow 13.0.0 had no upstream fix on PyPI. Bumping that pin
    must drop the flag from the pip_audit command, not merely from a comment.
    """
    workflow = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    commands = _pip_audit_commands(workflow)
    assert commands
    ignore = "--ignore-vuln CVE-2026-137940"
    if _pillow_pins("requirements-synthid-scorer.txt") == ["Pillow==13.0.0"]:
        assert all(ignore in command for command in commands)
        assert "2026-12-28" in workflow
        assert "pillow 13.0.0 had no upstream fix" in workflow
        assert "Remove this ignore once Pillow ships a patched release." in workflow
    else:
        assert all(ignore not in command for command in commands)
