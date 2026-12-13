"""RFoldSearch web server.

A structure is uploaded (or pasted), tokenised with the deployed VQ-VAE and
searched against one or more resident databases. Each search is stored
under a short id, so ``/result/<id>`` is a shareable page and survives a
restart; the hit tables, alignments and superpositions are served from
that record by the JSON API and rendered by static/index.html.

Databases are declared in RFOLDSEARCH_DBS as pipe-separated key=label:path
entries, so the same server can hold the experimental sets and a
half-million predicted one.

Searches run on a small thread pool and are bounded by a semaphore: a
search holds a core for its duration, so accepting more concurrent work
than there are cores makes every request slower without serving anyone
sooner. When every slot is taken a request waits in a short, bounded
queue (QUEUE_MAX requests, QUEUE_WAIT seconds each); past either bound
the server answers 503 "busy" rather than letting the backlog grow.
"""
from __future__ import annotations

import asyncio
import csv
import gzip
import io
import json
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from starlette.datastructures import UploadFile as StarletteUpload
from fastapi.responses import (FileResponse, JSONResponse, PlainTextResponse,
                               Response)
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from rfoldsearch.usalign import USalignStopped

from . import remote
from .engine import Engine, first_rna_chain

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "static"
EXAMPLES = STATIC / "examples"

MAX_UPLOAD = int(os.environ.get("RFOLDSEARCH_MAX_UPLOAD_MB", "32")) * 1024 * 1024
# Each search already uses many threads and searches of one database are
# serialised by its lock, so extra slots only add CPU contention: on the
# 28-core host, 12 simultaneous searches finished in 29 s with 1 slot, 39 s
# with 2 and 62 s with 6. Two keeps one slot free beside a long TM search.
MAX_CONCURRENT = int(os.environ.get("RFOLDSEARCH_MAX_CONCURRENT", "2"))
QUEUE_MAX = int(os.environ.get("RFOLDSEARCH_QUEUE_MAX", "20"))
QUEUE_WAIT = float(os.environ.get("RFOLDSEARCH_QUEUE_WAIT_S", "120"))  # nginx read timeout is 300 s
BUSY = ("The server is busy right now (all search slots are in use). "
        "Please try again in a minute.")
TOP_N_CAP = int(os.environ.get("RFOLDSEARCH_TOP_N_CAP", "2000"))
# RFoldSearch-TM runs US-align on every candidate (seconds each for a long
# rRNA), so its pool is capped well below TOP_N_CAP and the whole rerank is
# time-boxed. The box also ends before nginx's 300 s read timeout, counted
# from the request's arrival so time spent in the queue is included.
TM_TOP_N_CAP = int(os.environ.get("RFOLDSEARCH_TM_TOP_N_CAP", "200"))
TM_TIMEOUT = float(os.environ.get("RFOLDSEARCH_TM_TIMEOUT_S", "180"))
REQUEST_BUDGET = 280.0
JOBS_DIR = Path(os.environ.get("RFOLDSEARCH_JOBS_DIR", HERE.parent / "jobs"))
JOB_CACHE = 200                         # records kept in memory
JOB_ID = re.compile(r"^[A-Za-z0-9_-]{8,32}$")

app = FastAPI(title="RFoldSearch", docs_url="/api/docs",
              openapi_url="/api/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=4096)   # full-atom PDB text compresses ~10x
engine = Engine(spec=os.environ.get("RFOLDSEARCH_DBS", ""),
                model=os.environ.get("RFOLDSEARCH_MODEL") or None)
pool = ThreadPoolExecutor(max_workers=MAX_CONCURRENT,
                          thread_name_prefix="rfsearch")
slots = asyncio.Semaphore(MAX_CONCURRENT)
_waiting = 0                            # requests queued for a slot


async def _take_slot() -> None:
    """Acquire a search slot, waiting in the bounded queue if all are busy.

    Polls instead of awaiting slots.acquire() under wait_for, so a timeout
    can never cancel an acquire that already succeeded and leak a slot;
    acquire() on an unlocked semaphore returns without yielding, so the
    check-then-take below is atomic on the event loop."""
    global _waiting
    if not slots.locked():
        await slots.acquire()
        return
    if _waiting >= QUEUE_MAX:
        raise HTTPException(503, BUSY)
    _waiting += 1
    try:
        deadline = time.monotonic() + QUEUE_WAIT
        while slots.locked():
            if time.monotonic() >= deadline:
                raise HTTPException(503, BUSY)
            await asyncio.sleep(0.25)
        await slots.acquire()
    finally:
        _waiting -= 1


_jobs: "OrderedDict[str, dict]" = OrderedDict()


# ---- job records -----------------------------------------------------
def _save_job(job: dict) -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = JOBS_DIR / f".{job['id']}.json"
    tmp.write_text(json.dumps(job))
    tmp.replace(JOBS_DIR / f"{job['id']}.json")
    _remember(job)


def _remember(job: dict) -> None:
    _jobs[job["id"]] = job
    _jobs.move_to_end(job["id"])
    while len(_jobs) > JOB_CACHE:
        _jobs.popitem(last=False)


def _load_job(job_id: str) -> dict:
    if not JOB_ID.match(job_id):
        raise HTTPException(404, "no such result")
    if job_id in _jobs:
        _jobs.move_to_end(job_id)
        return _jobs[job_id]
    path = JOBS_DIR / f"{job_id}.json"
    if not path.exists():
        raise HTTPException(404, "no such result (it may have expired)")
    job = json.loads(path.read_text())
    _remember(job)
    return job


def _query_entry(job: dict) -> dict:
    q = job["query"]
    return {"tokens": np.asarray(q["tokens"], np.int64),
            "coords": np.asarray(q["coords"], np.float32),
            "mask": np.asarray(q["mask"], bool), "seq": q.get("seq")}


def _public(job: dict) -> dict:
    """The record minus the query coordinates, which only the server uses."""
    out = {k: v for k, v in job.items() if k != "query"}
    out["query"] = {k: v for k, v in job["query"].items()
                    if k not in ("coords", "mask", "tokens")}
    return out


# ---- startup / health -------------------------------------------------
@app.on_event("startup")
def _startup():
    try:
        engine.load()
    except Exception as exc:                      # keep /api/health honest
        engine.error = f"{type(exc).__name__}: {exc}"
        print(f"[startup] FAILED {engine.error}", flush=True)


@app.get("/api/health")
def health():
    return {
        "ready": engine.ready,
        "error": engine.error,
        "databases": [h.info() for h in engine.databases.values()]
                     + [d for d in (remote.info(k) for k in remote.REMOTE) if d],
        "max_concurrent": MAX_CONCURRENT,
        "busy_slots": MAX_CONCURRENT - slots._value,
        "queued": _waiting,
        "queue_max": QUEUE_MAX,
        "top_n_cap": TOP_N_CAP,
        "tm_top_n_cap": TM_TOP_N_CAP,
        "tm_timeout_s": TM_TIMEOUT,
        "max_upload_mb": MAX_UPLOAD // (1024 * 1024),
        "usalign": bool(os.environ.get("USALIGN")),
    }


@app.get("/api/examples")
def examples():
    index = EXAMPLES / "index.json"
    return json.loads(index.read_text()) if index.exists() else []


# ---- search ------------------------------------------------------------
@app.post("/api/search")
async def search(request: Request):
    arrived = time.monotonic()
    # Parsed here rather than through Form(...) parameters: Starlette caps a
    # non-file form field at 1 MB, and pasted coordinates of a long rRNA
    # chain are larger than that.
    try:
        form = await request.form(max_part_size=MAX_UPLOAD + 1)
    except Exception as exc:
        if "exceeded maximum size" in str(exc):
            raise HTTPException(413, f"structure larger than {MAX_UPLOAD // (1024 * 1024)} MB")
        raise HTTPException(400, f"could not read the form: {exc}")

    def field(key, default=None, kind=str):
        value = form.get(key)
        if value is None or isinstance(value, StarletteUpload) or value == "":
            return default
        try:
            return kind(value)
        except ValueError:
            raise HTTPException(422, f"{key} must be {'an integer' if kind is int else 'text'}")

    structure = form.get("structure")
    if not isinstance(structure, StarletteUpload):
        structure = None
    text = field("text")
    databases, database = field("databases"), field("database")
    top_k, top_n = field("top_k", 50, int), field("top_n", 200, int)
    min_diag = field("min_diag", 2, int)
    rerank = field("rerank", "tm_a")
    tie_seed = field("tie_seed", None, int)

    if not engine.ready:
        raise HTTPException(503, engine.error or "server still loading")
    keys = [k.strip() for k in (databases or database or "").split(",") if k.strip()]
    if not keys:
        keys = list(engine.databases)[:1]
    unknown = [k for k in keys if k not in engine.databases
               and not (k in remote.REMOTE and remote.info(k))]
    if unknown:
        raise HTTPException(400, f"unknown database {unknown[0]!r}; choose from "
                                 f"{sorted(engine.databases)}")
    if rerank not in ("tm_a", "tm"):
        raise HTTPException(400, "rerank must be 'tm_a' or 'tm'")
    if not 1 <= top_k <= 1000:
        raise HTTPException(400, "top_k must be between 1 and 1000")
    if not 1 <= top_n <= TOP_N_CAP:
        raise HTTPException(400, f"top_n must be between 1 and {TOP_N_CAP}")
    if rerank == "tm" and top_n > TM_TOP_N_CAP:
        raise HTTPException(400, f"RFoldSearch-TM supports at most {TM_TOP_N_CAP} "
                                 f"candidates (top_n); use RFoldSearch for a deeper pool")
    if not 1 <= min_diag <= 8:
        raise HTTPException(400, "min_diag must be between 1 and 8")

    if structure is not None and structure.filename:
        data, name = await structure.read(), structure.filename
    elif text and text.strip():
        data = text.encode()
        name = "pasted.cif" if "_atom_site" in text else "pasted.pdb"
    else:
        raise HTTPException(400, "upload a structure file or paste one")
    if not data:
        raise HTTPException(400, "empty upload")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"structure larger than "
                                 f"{MAX_UPLOAD // (1024 * 1024)} MB")

    await _take_slot()
    # Set when the client goes away, so a TM rerank nobody will read is killed
    # (with its US-align process group) and the slot comes back.
    cancel = threading.Event()

    async def _watch_disconnect():
        while not cancel.is_set():
            if await request.is_disconnected():
                cancel.set()
                return
            await asyncio.sleep(1.0)

    watcher = asyncio.create_task(_watch_disconnect())
    try:
        if await request.is_disconnected():          # gave up while queued
            raise HTTPException(503, "search cancelled: the client disconnected")
        loop = asyncio.get_running_loop()
        deadline = (min(time.monotonic() + TM_TIMEOUT, arrived + REQUEST_BUDGET)
                    if rerank == "tm" else None)
        try:
            data, notice = await loop.run_in_executor(pool, first_rna_chain, data, name)
        except Exception:               # unreadable here; the encoder reports why
            notice = None
        try:
            enc = await loop.run_in_executor(pool, engine.tokenise, data, name)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except Exception as exc:
            raise HTTPException(422, f"could not parse the structure: "
                                     f"{type(exc).__name__}: {exc}")
        results = {}
        for key in keys:
            try:
                if key in remote.REMOTE:
                    results[key] = await loop.run_in_executor(
                        pool, remote.search, key, data, name, top_k,
                        min(top_n, TOP_N_CAP), min_diag, rerank, tie_seed)
                    continue
                results[key] = await loop.run_in_executor(
                    pool, engine.search, key, enc, top_k,
                    min(top_n, TOP_N_CAP), min_diag, rerank, tie_seed,
                    deadline, cancel)
            except USalignStopped as exc:
                if exc.reason == "cancelled":
                    raise HTTPException(503, "search cancelled: the client disconnected")
                raise HTTPException(504, f"RFoldSearch-TM did not finish within "
                                         f"{TM_TIMEOUT:.0f} s and was stopped. Try fewer "
                                         f"candidates or databases, or use RFoldSearch.")
            except remote.Offline:
                raise HTTPException(502, f"the {key!r} database server is "
                                         f"offline; try again later")
            except remote.RemoteError as exc:
                raise HTTPException(exc.status if exc.status < 500 else 502, exc.detail)
            except FileNotFoundError as exc:      # US-align absent
                raise HTTPException(501, f"TM reranking unavailable on this "
                                         f"server: {exc}")
            except ValueError as exc:             # e.g. query too short for k-mer
                raise HTTPException(422, str(exc))
    finally:
        watcher.cancel()
        slots.release()

    job = {
        "id": secrets.token_urlsafe(9),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "params": {"databases": keys, "top_k": top_k, "top_n": top_n,
                   "min_diag": min_diag, "rerank": rerank, "tie_seed": tie_seed},
        "query": {"filename": name, "n_tokens": int(len(enc["tokens"])),
                  "seq": enc.get("seq"),
                  "tokens": np.asarray(enc["tokens"]).tolist(),
                  "coords": np.round(np.asarray(enc["coords"], float), 3).tolist(),
                  "mask": np.asarray(enc["mask"]).astype(bool).tolist(),
                  **({"notice": notice} if notice else {})},
        "results": results,
    }
    _save_job(job)
    # the upload itself, so the 3D view can draw the query with all its atoms
    (JOBS_DIR / f"{job['id']}.query.gz").write_bytes(gzip.compress(data))
    return JSONResponse(_public(job))


# ---- stored results -------------------------------------------------------
@app.get("/api/result/{job_id}")
def result(job_id: str):
    return JSONResponse(_public(_load_job(job_id)))


def _hit(job: dict, db: str, rank: int) -> dict:
    res = job["results"].get(db)
    if res is None or not 1 <= rank <= len(res["hits"]):
        raise HTTPException(404, "no such hit")
    return res["hits"][rank - 1]


def _remote_hit(job: dict, db: str, rank: int, what: str) -> bytes:
    rid = job["results"][db].get("remote_job")
    if not rid:
        raise HTTPException(410, "the remote result is no longer available")
    try:
        return remote.fetch(db, rid, rank, what)
    except remote.Offline:
        raise HTTPException(502, f"the {db!r} database server is offline")
    except remote.RemoteError as exc:
        raise HTTPException(exc.status if exc.status < 500 else 502, exc.detail)


@app.get("/api/result/{job_id}/{db}/{rank}/alignment")
def hit_alignment(job_id: str, db: str, rank: int):
    """Alignment for a hit beyond RFOLDSEARCH_ALIGN_MAX (computed on demand)."""
    job = _load_job(job_id)
    hit = _hit(job, db, rank)
    if db in remote.REMOTE:
        return JSONResponse(json.loads(_remote_hit(job, db, rank, "alignment")))
    if db not in engine.databases:
        raise HTTPException(410, "database no longer served")
    return engine.alignment(engine.databases[db], _query_entry(job), hit["target"])


@app.get("/api/result/{job_id}/{db}/{rank}/structure",
         response_class=PlainTextResponse)
def hit_structure(job_id: str, db: str, rank: int):
    """PDB text: query as chain A, the hit superposed onto it as chain B."""
    job = _load_job(job_id)
    hit = _hit(job, db, rank)
    if db in remote.REMOTE:
        return _remote_hit(job, db, rank, "structure").decode()
    if db not in engine.databases:
        raise HTTPException(410, "database no longer served")
    # a hit drawn with all its atoms is kept: the RCSB fetch is slow for large chains
    cached = JOBS_DIR / f"{job_id}.{db}.{rank}.pdb.gz"
    if cached.exists():
        return gzip.decompress(cached.read_bytes()).decode()
    try:
        upload = JOBS_DIR / f"{job_id}.query.gz"
        qfile = ((gzip.decompress(upload.read_bytes()), job["query"]["filename"])
                 if upload.exists() else None)
        text = engine.superposition_pdb(db, _query_entry(job), hit["target"], qfile)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if text.startswith("REMARK   1 FULLATOM") and " B" in text.split("\n", 1)[0]:
        cached.write_bytes(gzip.compress(text.encode()))
    return text


TSV_FIELDS = ["database", "rank", "target", "pdb", "chain", "auth_asym", "desc",
              "organism", "method", "resolution", "sw_score", "bits", "evalue",
              "raw_evalue", "structure_score", "tm_a", "aligned", "tm_mean",
              "tm_query", "tm_target", "q_start", "q_end",
              "t_start", "t_end", "q_len", "t_len", "n_aligned", "seq_identity",
              "token_identity",
              "rmsd", "rr3dd_fold", "rr3dd_fold_size", "rr3dd_representative"]


@app.get("/api/result/{job_id}/download")
def download(job_id: str, format: str = "tsv"):
    job = _load_job(job_id)
    if format == "json":
        return Response(json.dumps(_public(job), indent=1),
                        media_type="application/json",
                        headers={"Content-Disposition":
                                 f'attachment; filename="rfoldsearch_{job_id}.json"'})
    buf = io.StringIO()
    w = csv.DictWriter(buf, TSV_FIELDS, delimiter="\t", extrasaction="ignore")
    w.writeheader()
    for db, res in job["results"].items():
        # databases labelled with RR3DD folds: an unclassified chain is N/A
        na = {k: "N/A" for k in TSV_FIELDS if k.startswith("rr3dd_")} \
            if (res.get("database") or {}).get("rr3dd") else {}
        for hit in res["hits"]:
            row = {**na, **hit, **(hit.get("aln") or {}), "database": db}
            w.writerow({k: row.get(k, "") for k in TSV_FIELDS})
    return Response(buf.getvalue(), media_type="text/tab-separated-values",
                    headers={"Content-Disposition":
                             f'attachment; filename="rfoldsearch_{job_id}.tsv"'})


# ---- pages ------------------------------------------------------------------
# browsers must revalidate the page, so a redeploy is seen at once (app.js is versioned in it)
PAGE_HEADERS = {"Cache-Control": "no-cache"}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)


@app.get("/tutorial")
def tutorial_page():
    return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)


@app.get("/result/{job_id}")
def result_page(job_id: str):
    return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)


app.mount("/static", StaticFiles(directory=STATIC), name="static")
