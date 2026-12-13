"""Build the RR3DD fold sidecar the web server annotates PDB hits with.

RR3DD (http://www.rnabinding.com/RR3DD/) classifies experimental RNA chains
into folds by global structural similarity (RMalign RMscore, average-linkage
clustering); each fold has a centre chain. The web server shows a hit's fold,
the fold's size and its centre next to the Rfam annotation. Nothing in the
search index changes: this file is read at start-up and only labels hits.

Chains are named ``<PDB id>_<author chain id>`` in RR3DD (``1ASY_R``), so
a hit is looked up by its PDB id and ``auth_asym``. Chain ids are case
sensitive (``4V4Q_A`` and ``4V4Q_a`` are different chains).

Input is either the RR3DD 1.0 download tables (``RR3DD_Table_S1.xls``, PDB
format chains, and ``RR3DD_Table_S3.xls``, mmCIF chains; columns ID, Fold,
length, Core_structure, ...) or a tab-separated table with a header naming
``id``, ``cluster`` and optionally ``representative`` (for later releases).

    python build_rr3dd.py --xls RR3DD_Table_S1.xls RR3DD_Table_S3.xls \
        --version 1.0 --release 2021-07-29 --out rr3dd.json

Writes ``{"name", "version", "release", "url", "fold_url", "built",
"n_chains", "n_folds", "folds": {fold: {"size", "rep"}},
"chains": {"1ASY_R": fold}}``.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from collections import Counter

URL = "http://www.rnabinding.com/RR3DD/"
FOLD_URL = URL + "db.php?q={fold}"


def _fold(v) -> str:
    """Fold ids as plain strings: 14.0 (from a spreadsheet) -> '14'."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip()
    return s[:-2] if s.endswith(".0") and s[:-2].isdigit() else s


def read_xls(paths):
    import pandas as pd                       # needs xlrd for .xls
    rows = []
    for p in paths:
        df = pd.read_excel(p, header=None)
        # the first row is the table caption; find the header row
        head = next(i for i in range(min(len(df), 10))
                    if str(df.iat[i, 0]).strip() == "ID")
        df = pd.read_excel(p, header=head)
        df.columns = [str(c).strip() for c in df.columns]
        for _, r in df.iterrows():
            if pd.isna(r.get("ID")) or pd.isna(r.get("Fold")):
                continue
            rows.append((str(r["ID"]).strip(), _fold(r["Fold"]),
                         None if pd.isna(r.get("Core_structure"))
                         else str(r["Core_structure"]).strip()))
    return rows


def read_tsv(path):
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        cols = {c.lower(): c for c in rd.fieldnames or []}
        if "id" not in cols or "cluster" not in cols:
            sys.exit(f"{path}: needs 'id' and 'cluster' columns")
        rep = cols.get("representative")
        return [(r[cols["id"]].strip(), _fold(r[cols["cluster"]]),
                 (r[rep].strip() or None) if rep else None) for r in rd]


def build(rows, version, release):
    chains, reps = {}, {}
    for cid, fold, rep in rows:
        pdb, sep, ch = cid.partition("_")
        if not sep or len(pdb) != 4 or not ch:
            sys.exit(f"unexpected chain id {cid!r}")
        cid = f"{pdb.upper()}_{ch}"
        if chains.get(cid, fold) != fold:
            sys.exit(f"{cid} is in folds {chains[cid]} and {fold}")
        chains[cid] = fold
        if rep:
            rep = f"{rep[:4].upper()}{rep[4:]}"
            if reps.get(fold, rep) != rep:
                sys.exit(f"fold {fold} has two representatives")
            reps[fold] = rep
    size = Counter(chains.values())
    for fold, rep in reps.items():
        if chains.get(rep) != fold:
            sys.exit(f"representative {rep} is not a member of fold {fold}")
    key = lambda f: (0, int(f)) if f.isdigit() else (1, f)
    return {"name": "RR3DD", "version": version, "release": release,
            "url": URL, "fold_url": FOLD_URL,
            "built": dt.date.today().isoformat(),
            "n_chains": len(chains), "n_folds": len(size),
            "folds": {f: {"size": size[f], "rep": reps.get(f)}
                      for f in sorted(size, key=key)},
            "chains": dict(sorted(chains.items()))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--xls", nargs="+", help="RR3DD 1.0 Table S1/S3 .xls")
    src.add_argument("--tsv", help="tab-separated id, cluster[, representative]")
    ap.add_argument("--version", required=True)
    ap.add_argument("--release", required=True, help="data release date")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = read_xls(a.xls) if a.xls else read_tsv(a.tsv)
    out = build(rows, a.version, a.release)
    with open(a.out, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"{a.out}: {out['n_chains']:,} chains in {out['n_folds']:,} folds "
          f"(RR3DD {a.version}, {a.release})")


if __name__ == "__main__":
    main()
