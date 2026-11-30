"""Tests for format routing: unknown kind + header-only classification."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from format_dispatch import classify, classify_bytes


def _boom(*_args, **_kwargs):
    raise AssertionError("full read_bytes() was not expected here")


def test_classify_extension_wins_without_reading(monkeypatch, tmp_path):
    f = tmp_path / "note.txt"
    f.write_bytes(b"anything, the extension decides")
    monkeypatch.setattr(Path, "read_bytes", _boom)
    assert classify(f) == "text"


def test_classify_header_sniffs_image_without_full_read(monkeypatch, tmp_path):
    f = tmp_path / "no_extension"
    f.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    monkeypatch.setattr(Path, "read_bytes", _boom)
    assert classify(f) == "image"


def test_classify_header_sniffs_pdf_without_full_read(monkeypatch, tmp_path):
    f = tmp_path / "no_extension"
    f.write_bytes(b"%PDF-1.7\n" + b"0" * 100)
    monkeypatch.setattr(Path, "read_bytes", _boom)
    assert classify(f) == "container"


def test_classify_zip_needs_full_read_for_central_directory(tmp_path):
    # Extension-less DOCX: the container signature lives in the central
    # directory at the end of the archive, so the full file must be read.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
    f = tmp_path / "no_extension"
    f.write_bytes(buf.getvalue())
    assert classify(f) == "container"


def test_classify_truncated_zip_header_is_unknown(tmp_path):
    f = tmp_path / "no_extension"
    f.write_bytes(b"PK\x03\x04this is not a real zip")
    assert classify(f) == "unknown"


def test_classify_unknown_for_unrecognized_bytes(tmp_path):
    f = tmp_path / "no_extension"
    f.write_bytes(b"just plain text with no magic and no extension")
    assert classify(f) == "unknown"


def test_classify_bytes_unknown_fallback():
    assert classify_bytes(b"random bytes \x00\xff", None) == "unknown"
    assert classify_bytes(b"\x89PNG\r\n\x1a\nrest", None) == "image"
    assert classify_bytes(b"PK\x03\x04rest", None) == "unknown"  # not a full zip


def test_allowlisted_suffix_cannot_escape_a_directory():
    """A client filename only selects a fixed extension, never a path component."""
    from format_dispatch import KNOWN_EXTS, allowlisted_suffix

    samples = (
        "../../etc/passwd",
        "/etc/passwd",
        "..\\..\\windows\\win.ini",
        "notes.md\x00.png",
        "C:/abs/file.docx",
        "name.md/../../x",
        "....png",
        "",
    )
    for name in samples:
        ext = allowlisted_suffix(name)
        assert ext == "" or ext in KNOWN_EXTS
        assert "/" not in ext
        assert "\\" not in ext
        assert "\x00" not in ext
        assert ".." not in ext


def test_malicious_suffix_is_not_opened(tmp_path, monkeypatch):
    """Suffix sniffing builds a throwaway Path and must not open the host file."""
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"topsecret")
    opened: list[Path] = []
    real_open = Path.open

    def spy(self, *args, **kwargs):
        opened.append(Path(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    assert classify_bytes(b"%PDF-1.7\n", "../../secret.txt") == "container"
    assert classify_bytes(b"hello", "/etc/passwd") == "unknown"
    assert classify_bytes(b"hello", "notes.md\x00.png") == "unknown"
    # Sniffing must not open any path, not only the canary. The canary read
    # below is the one intentional open, after this assertion.
    assert opened == []
    monkeypatch.undo()
    assert secret.read_bytes() == b"topsecret"
