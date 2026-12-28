"""Optional backends must use the patched Pillow release."""

from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "service" / "scripts"


def _pillow_pins(filename):
    lines = (SCRIPTS / filename).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.lower().startswith("pillow==")]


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


def test_pip_audit_ignores_unfixed_pillow_cve_only_while_unpatched():
    """The scorer pin is what CI audits. Ignore CVE-2026-137940 only while it is 13.0.0.

    On 2026-12-28, pillow 13.0.0 had no upstream fix on PyPI. Bumping that pin
    must drop the ignore.
    """
    workflow = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    ignore = "--ignore-vuln CVE-2026-137940"
    if _pillow_pins("requirements-synthid-scorer.txt") == ["Pillow==13.0.0"]:
        assert ignore in workflow
        assert "2026-12-28" in workflow
        assert "pillow 13.0.0 had no upstream fix" in workflow
        assert "Remove this ignore once Pillow ships a patched release." in workflow
    else:
        assert ignore not in workflow
