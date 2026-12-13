"""RR3DD fold labels for the web server: sidecar builder and hit lookup."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1].joinpath("webserver")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build_rr3dd = _load("build_rr3dd", WEB.joinpath("scripts", "build_rr3dd.py"))


@pytest.fixture(scope="module")
def engine():
    sys.path.insert(0, str(WEB))
    try:
        from app import engine as mod
    finally:
        sys.path.remove(str(WEB))
    return mod


ROWS = [("1asy_R", "14", "3WFS_B"), ("3WFS_B", "14", "3WFS_B"),
        ("4V4Q_A", "2", "4V4Q_a"), ("4V4Q_a", "2", "4V4Q_a")]


def test_build_counts_and_normalises():
    d = build_rr3dd.build(ROWS, "1.0", "2021-07-29")
    assert d["n_chains"] == 4 and d["n_folds"] == 2
    assert d["chains"]["1ASY_R"] == "14"          # PDB id upper-cased
    assert d["chains"]["4V4Q_A"] == "2" and d["chains"]["4V4Q_a"] == "2"
    assert d["folds"]["14"] == {"size": 2, "rep": "3WFS_B"}
    assert list(d["folds"]) == ["2", "14"]        # numeric order
    assert "{fold}" in d["fold_url"]


@pytest.mark.parametrize("rows", [
    [("1ASY_R", "14", None), ("1ASY_R", "15", None)],     # chain in two folds
    [("1ASY_R", "14", "9XYZ_A")],                         # centre not a member
    [("1ASY", "14", None)],                               # no chain id
])
def test_build_rejects_inconsistent_tables(rows):
    with pytest.raises(SystemExit):
        build_rr3dd.build(rows, "x", "x")


def test_fold_ids_from_spreadsheet_floats():
    assert build_rr3dd._fold(14.0) == "14"
    assert build_rr3dd._fold("14.0") == "14"
    assert build_rr3dd._fold("fold-7") == "fold-7"


def test_read_tsv(tmp_path):
    p = tmp_path.joinpath("rr3dd.tsv")
    p.write_text("ID\tCluster\tRepresentative\n1ASY_R\t14\t3WFS_B\n3WFS_B\t14\t3WFS_B\n")
    rows = build_rr3dd.read_tsv(str(p))
    assert rows == [("1ASY_R", "14", "3WFS_B"), ("3WFS_B", "14", "3WFS_B")]


def test_lookup_uses_author_chain(engine):
    table = build_rr3dd.build(ROWS, "1.0", "2021-07-29")
    # PDB-RNA names chains by label_asym_id; RR3DD by the author chain
    hit = engine.rr3dd_fold(table, {"pdb": "1asy", "chain": "B", "auth_asym": "R"})
    assert hit == {"rr3dd_fold": "14", "rr3dd_fold_size": 2,
                   "rr3dd_representative": "3WFS_B"}
    assert engine.rr3dd_fold(table, {"pdb": "4V4Q", "auth_asym": "a"})["rr3dd_fold"] == "2"
    assert engine.rr3dd_fold(table, {"pdb": "1ASY", "chain": "R"}) is None   # no author id
    assert engine.rr3dd_fold(table, {"pdb": "1ASY", "auth_asym": "S"}) is None
    assert engine.rr3dd_fold(table, {}) is None                              # NuFold model
    assert engine.rr3dd_fold(None, {"pdb": "1ASY", "auth_asym": "R"}) is None


def test_load_missing_or_broken_sidecar(engine, tmp_path):
    assert engine.load_rr3dd(None) is None
    assert engine.load_rr3dd(str(tmp_path.joinpath("none.json"))) is None
    bad = tmp_path.joinpath("bad.json")
    bad.write_text(json.dumps({"chains": {}}))
    assert engine.load_rr3dd(str(bad)) is None
    good = tmp_path.joinpath("good.json")
    good.write_text(json.dumps(build_rr3dd.build(ROWS, "1.0", "2021-07-29")))
    assert engine.load_rr3dd(str(good))["n_folds"] == 2
