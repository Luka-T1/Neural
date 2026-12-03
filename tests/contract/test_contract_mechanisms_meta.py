"""Contract: every mechanism module exposes CONFIDENCE and a well-formed PARAMS_META with sources."""
import importlib

import pytest

MODULES = ["hh", "synapses", "stdp", "da_stdp", "homeostasis", "cpg"]
LEVELS = {"established", "strongly_supported", "incomplete", "hypothesis", "speculative"}


def _mod(name):
    return importlib.import_module(f"neural.mechanisms.{name}")


@pytest.mark.parametrize("name", MODULES)
def test_confidence_allowed(name):
    assert _mod(name).CONFIDENCE in LEVELS


@pytest.mark.parametrize("name", MODULES)
def test_params_meta_complete_and_traceable(name):
    meta = _mod(name).PARAMS_META
    assert isinstance(meta, dict) and meta
    for p, m in meta.items():
        for k in ("value", "unit", "source", "confidence"):
            assert k in m, f"{name}.{p} lacks '{k}'"
        assert m["confidence"] in LEVELS, f"{name}.{p}"
        parts = [s.strip() for s in str(m["source"]).split(";") if s.strip()]
        assert parts, f"{name}.{p} has empty source"
