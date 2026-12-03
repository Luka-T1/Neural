"""Merge consistency: doi_status vocabulary and no TBD markers in mechanism code."""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MECHS = ["hh", "synapses", "stdp", "da_stdp", "homeostasis", "cpg"]
DOI_ALLOWED = {"needs-verify", "verified", "none"}


def _meta(name):
    return importlib.import_module(f"neural.mechanisms.{name}").PARAMS_META


@pytest.mark.parametrize("mech", MECHS)
def test_doi_status_vocabulary(mech):
    for key, meta in _meta(mech).items():
        status = meta.get("doi_status")
        assert status is None or status in DOI_ALLOWED, f"{mech}.{key}: {status!r}"
        assert "TBD" not in str(status)


def test_no_tbd_in_mechanism_code():
    for p in (ROOT / "neural" / "mechanisms").glob("*.py"):
        assert "TBD-verify" not in p.read_text(encoding="utf-8"), p.name
