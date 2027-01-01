"""Sidecar transformers pins must stay on the patched side of CVE-2026-145808.

Every transformers release before 5.25.0 is affected (GHSA-p9cj-vqc4-6qf6).
The two optional-backend requirement files are what Dependabot alerts on.
"""

from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "service" / "scripts"


def _requirement(filename, name):
    prefix = name.lower()
    for raw in (SCRIPTS / filename).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.lower().startswith(prefix):
            return line
    raise AssertionError(f"{name} missing from {filename}")


def test_ctrlregen_transformers_is_patched():
    assert _requirement("requirements-ctrlregen.txt", "transformers") == "transformers>=5.25.0"


def test_markllm_transformers_is_patched():
    assert _requirement("requirements-markllm.txt", "transformers") == "transformers>=5.25.0"
