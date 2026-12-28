"""Sidecar transformers pins must keep resolving on the hub 1.x research stack.

Verified against PyPI requires_dist and ``pip install --dry-run``:

* ``transformers==5.25.0`` requires ``huggingface-hub>=2.4.0,<3.0`` and
  ``tokenizers>=0.23.1,<0.24.0``.
* ``transformers==5.24.1`` requires ``huggingface-hub>=1.31.0,<3.0`` and the
  same tokenizers range. It is the newest 5.x release that still overlaps
  ``huggingface-hub<2``.
* ``diffusers==0.38.0``, ``datasets==5.0.1``, and ``sentence-transformers==6.1.0``
  each require ``huggingface-hub<2``. Moving only the hub pin to 2.x does not
  resolve ``transformers==5.25.0`` against those pins.
* ``huggingface_hub==1.33.0`` is the newest 1.x release (``>=1.31.0`` and ``<2``).
* ``tokenizers==0.23.3`` is the newest 0.23 release and allows hub ``<3``.
"""

from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "service" / "scripts"


def _pins(filename: str) -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw in (SCRIPTS / filename).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if "==" not in line:
            continue
        name, version = line.split("==", 1)
        pins[name.strip().lower().replace("-", "_")] = version.strip()
    return pins


def test_ctrlregen_transformers_stays_compatible_with_diffusers_hub_ceiling():
    pins = _pins("requirements-ctrlregen.txt")
    assert pins["diffusers"] == "0.38.0"
    assert pins["transformers"] == "5.24.1"
    assert pins["tokenizers"] == "0.23.3"
    assert pins["huggingface_hub"] == "1.33.0"


def test_markllm_transformers_stays_compatible_with_datasets_and_sentence_transformers():
    pins = _pins("requirements-markllm.txt")
    semantic = _pins("requirements-semantic.txt")
    assert pins["datasets"] == "5.0.1"
    assert semantic["sentence_transformers"] == "6.1.0"
    assert pins["transformers"] == "5.24.1"
    assert pins["tokenizers"] == "0.23.3"
    assert pins["huggingface_hub"] == "1.33.0"
