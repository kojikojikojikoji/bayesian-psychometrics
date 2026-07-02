"""Unit tests for scripts/download_data.py (TC-7): network is mocked."""

from __future__ import annotations

import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"


@pytest.fixture()
def download_data(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["download_data"] = module
    spec.loader.exec_module(module)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    yield module
    sys.modules.pop("download_data", None)


def _fake_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("BIG5/data.csv", "E1\tengnat\tgender\n3\t1\t1\n")
        archive.writestr("BIG5/codebook.txt", "E2 reversed")
    return buffer.getvalue()


def test_download_extracts_zip(monkeypatch, download_data, tmp_path):
    calls = []

    def fake_fetch(url, **kwargs):
        calls.append(url)
        return _fake_zip()

    monkeypatch.setattr(download_data, "fetch", fake_fetch)
    assert download_data.main() == 0
    assert (tmp_path / "raw" / "BIG5" / "data.csv").exists()
    assert (tmp_path / "raw" / "BIG5" / "codebook.txt").exists()
    assert len(calls) == 1


def test_download_is_idempotent(monkeypatch, download_data, tmp_path):
    monkeypatch.setattr(download_data, "fetch", lambda url, **kwargs: _fake_zip())
    assert download_data.main() == 0

    def explode(url, **kwargs):
        raise AssertionError("must not re-download existing data")

    monkeypatch.setattr(download_data, "fetch", explode)
    assert download_data.main() == 0


def test_download_reports_failure(monkeypatch, download_data, capsys):
    def fail(url, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(download_data, "fetch", fail)
    assert download_data.main() == 1
    assert "download failed" in capsys.readouterr().err
