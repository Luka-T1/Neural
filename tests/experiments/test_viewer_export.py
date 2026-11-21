"""Interfejs eksperimenta: izvoz run-a i odvajanje signala organizma od posmatrača."""
import json

from experiments.dimension_escape.viewer.export import export_run, main


def test_export_run_fields():
    r = export_run("full", 0, 3, 120.0, sample_ms=2.0)
    m, F = r["meta"], r["frames"]
    assert m["organism"] == "naive" and m["pops"] == ["sens", "exc", "inh", "motor"] and m["N"] > 0
    assert len(F) == 60 and len(F[0]["x"]) == 3 and len(F[0]["sens"]) == 9 and len(F[0]["pm"]) == 4
    assert {"raster", "pop", "da", "nov", "tw", "dep", "q", "perp", "esc"} <= set(F[0])
    assert r["learn"] and len(r["learn"][0]["M"]) == 4 and len(r["learn"][0]["M"][0]) == 9


def test_export_innate_and_random():
    r = export_run("full", 0, 2, 40.0, organism="innate_cpg")
    assert r["meta"]["pops"] == ["sens", "exc", "inh", "cpg", "cpg_inh"] and not r["learn"]
    r = export_run("random_motor", 0, 2, 40.0)
    assert r["meta"]["N"] == 0 and "raster" not in r["frames"][0]


def test_main_writes_page(tmp_path):
    assert main(["--seeds", "0", "--dims", "2", "--duration-ms", "40", "--workers", "1", "--out", str(tmp_path)]) == 0
    js = (tmp_path / "data.js").read_text(encoding="utf-8")
    assert js.startswith("window.NEURAL_RUNS = ")
    runs = json.loads(js[len("window.NEURAL_RUNS = "):].rstrip().rstrip(";"))
    assert runs[0]["meta"]["seed"] == 0
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert '<script src="data.js"></script>' in html


def test_append_merges_runs(tmp_path):
    base = ["--dims", "2", "--duration-ms", "40", "--workers", "1", "--out", str(tmp_path)]
    main(["--seeds", "0"] + base)
    main(["--seeds", "1", "--organism", "innate_cpg", "--append"] + base)
    js = (tmp_path / "data.js").read_text(encoding="utf-8")
    runs = json.loads(js[len("window.NEURAL_RUNS = "):].rstrip().rstrip(";"))
    assert [(r["meta"]["organism"], r["meta"]["seed"]) for r in runs] == [("naive", 0), ("innate_cpg", 1)]
