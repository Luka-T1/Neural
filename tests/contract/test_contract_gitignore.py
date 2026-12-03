"""Contract: .gitignore is clean and keeps local runs and environments out of git."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _ignored(path):
    r = subprocess.run(["git", "check-ignore", "--no-index", "-q", path], cwd=ROOT, capture_output=True)
    return r.returncode == 0


def test_gitignore_has_no_conflict_markers_or_duplicates():
    lines = [l for l in (ROOT / ".gitignore").read_text().splitlines() if l.strip() and not l.startswith("#")]
    assert not any(l.startswith(("<<<<<<<", "=======", ">>>>>>>")) for l in lines)
    assert len(lines) == len(set(lines))
    assert lines[:2] == ["__pycache__/", "*.pyc"]


def test_local_outputs_ignored():
    for path in ("runs/x.json", ".venv/x", "experiments/dimension_escape/results/a/report.json",
                 "experiments/dimension_life/results/latest/x.json", "experiments/reasoning/results/a/x.json"):
        assert _ignored(path), path


def test_source_not_ignored():
    for path in ("neural/organism/brain.py", "tests/conftest.py", "README.md"):
        assert not _ignored(path), path
