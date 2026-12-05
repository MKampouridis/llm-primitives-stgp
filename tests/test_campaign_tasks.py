"""D-109: scripts/campaign_tasks.py writes records under a short temporary name."""

import errno
import importlib.util
from pathlib import Path

import pytest

from lpstgp import runner
from lpstgp.campaign.plan import source_digest

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "campaign_tasks", REPO_ROOT / "scripts" / "campaign_tasks.py"
)
campaign_tasks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign_tasks)

# The longest record name of the E5 extension: a seeded run at 30 x 15 (246 characters).
WORLDS = "+".join(f"x{14000 + i:05d}" for i in range(30))
NAME = f"e5x-TA-seed-revert__L1__{WORLDS}__r01.json.gz"
RECORD = {"run": "test", "value": 1.5, "worlds": 30}


def test_the_name_is_the_failing_one():
    assert len(NAME) == 246


def test_package_writer_fails_on_the_long_name(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "write_atomic_bytes", runner.write_atomic_bytes)
    with pytest.raises(OSError, match="File name too long") as info:
        runner.write_record(tmp_path / NAME, RECORD)
    assert info.value.errno == errno.ENAMETOOLONG


def test_short_temporary_names_write_the_long_name(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "write_atomic_bytes", runner.write_atomic_bytes)  # undone after
    before = source_digest()
    campaign_tasks.short_temporary_names()
    path = tmp_path / "tierS" / "records" / NAME
    runner.write_record(path, RECORD)
    assert runner.read_record(path) == RECORD
    assert sorted(p.name for p in path.parent.iterdir()) == [NAME]  # no temporary file left
    assert source_digest() == before  # src/lpstgp untouched


def test_same_bytes_as_the_package_writer(tmp_path, monkeypatch):
    short = tmp_path / "short.json.gz"
    runner.write_record(tmp_path / "package.json.gz", RECORD)
    monkeypatch.setattr(runner, "write_atomic_bytes", runner.write_atomic_bytes)
    campaign_tasks.short_temporary_names()
    runner.write_record(short, RECORD)
    assert short.read_bytes() == (tmp_path / "package.json.gz").read_bytes()
