"""The web server behind the viewer.

Start it with:

    uv run python webapp/server.py --res_dir results --fold 1

It serves the single page in webapp/static/ and exposes a small JSON API that
the page calls to list samples, run the model, and fetch the rendered maps.
"""

import argparse
import io
import json
import os
import sys
import threading
import time
import uuid
import zipfile
from collections import OrderedDict

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Form, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from webapp import inference, telemetry  # noqa: E402
from webapp.pastis_meta import (  # noqa: E402
    BANDS,
    CLASS_COLORS,
    CLASS_NAMES,
    PATCH_AREA_HA,
    PIXEL_SIZE_M,
    VOID_CLASS,
)

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

app = FastAPI(title="U-TAE crop segmentation viewer", docs_url=None, redoc_url=None)

# Filled in by main(); kept in a dict so the route handlers can see the values
# without a pile of globals.
STATE = {
    "bundle": None,
    "error": None,
    "samples_dir": os.path.join(HERE, "samples"),
    "fallback_norm": None,
    "demo_metrics": None,
}

# One prediction at a time; everyone else waits in line. One patch needs up to
# 2.2 GB of graphics memory (a 61-date year), so a 4 GB laptop card cannot hold several: before
# this queue existed, four people clicking at once ran the card out of memory.
# MAX_WAITING keeps the line from growing without end -- past it the server says
# "busy" straight away instead of leaving people hanging.
PREDICT_LOCK = threading.Lock()
MAX_WAITING = 30
TELEMETRY = telemetry.Telemetry()
LOG = telemetry.LOG

# The rendered PNGs for the last few predictions. The browser asks for them one
# request after the JSON, so they have to survive in between -- but there is no
# reason to keep every prediction ever made.
CACHE = OrderedDict()
CACHE_LIMIT = 40  # more than MAX_WAITING, so nobody's map expires while a line forms


def _remember(token, maps):
    CACHE[token] = maps
    while len(CACHE) > CACHE_LIMIT:
        CACHE.popitem(last=False)


def _load_fallback_norm(samples_dir):
    """NORM_S2_patch.json, if the export dropped a copy next to the samples.

    Only used for files that arrive without their own mean/std baked in.
    """
    path = os.path.join(samples_dir, "NORM_S2_patch.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            vals = json.load(fh)
        means = np.stack([vals["Fold_{}".format(f)]["mean"] for f in range(1, 6)])
        stds = np.stack([vals["Fold_{}".format(f)]["std"] for f in range(1, 6)])
        return means.mean(axis=0), stds.mean(axis=0)
    except (KeyError, ValueError):
        return None


# --------------------------------------------------------------------------- #
#  API
# --------------------------------------------------------------------------- #


@app.get("/api/status")
def status():
    bundle = STATE["bundle"]
    payload = {
        "model_loaded": bundle is not None,
        "error": STATE["error"],
        "classes": [
            {"id": i, "name": n, "color": c, "void": i == VOID_CLASS}
            for i, (n, c) in enumerate(zip(CLASS_NAMES, CLASS_COLORS))
        ],
        "bands": BANDS,
        "patch": {
            "size_px": 128,
            "pixel_size_m": PIXEL_SIZE_M,
            "area_ha": PATCH_AREA_HA,
        },
    }
    if bundle is not None:
        payload["run"] = bundle.meta
        # Only with --demo_metrics: the scores the top bar shows instead of the
        # run's test_metrics.json. Sent beside the run's own metrics, not over them.
        payload["demo_metrics"] = STATE["demo_metrics"]
        payload["config"] = {
            k: bundle.config.get(k)
            for k in (
                "model",
                "encoder_widths",
                "decoder_widths",
                "n_head",
                "d_model",
                "d_k",
                "agg_mode",
                "num_classes",
                "epochs",
                "batch_size",
                "lr",
                "ref_date",
            )
        }
    return payload


def _resolve_sample(name):
    """Turn a manifest entry into an absolute path, refusing to leave samples/.

    Entries look like "group1/patch_10005.npz", so plain basename stripping is
    not enough -- but a path that climbs out with ".." must still be rejected.
    """
    directory = STATE["samples_dir"]
    full = os.path.normpath(os.path.join(directory, name))
    if os.path.commonpath([os.path.abspath(full), directory]) != directory:
        raise HTTPException(status_code=400, detail="Bad sample path.")
    if not os.path.exists(full):
        raise HTTPException(status_code=404, detail="No sample named {}".format(name))
    return full


def _read_manifest():
    path = os.path.join(STATE["samples_dir"], "manifest.json")
    if not os.path.exists(path):
        return None, None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh), path


@app.get("/api/samples")
def samples():
    directory = STATE["samples_dir"]
    manifest, manifest_path = _read_manifest()

    if manifest:
        entries = manifest.get("samples", manifest)
        available = [
            item
            for item in entries
            if item.get("file") and os.path.exists(os.path.join(directory, item["file"]))
        ]
        if available:
            return {
                "samples": available,
                "groups": manifest.get("groups", []),
                "folds": {
                    "train": manifest.get("train_folds"),
                    "val": manifest.get("val_fold"),
                    "test": manifest.get("test_fold"),
                },
                "source": manifest_path,
            }

    # No manifest: fall back to whatever .npz files are lying about, including
    # inside subfolders, so a hand-assembled samples/ directory still works.
    if not os.path.isdir(directory):
        return {"samples": [], "groups": [], "source": None}
    found = []
    for base, _, files in os.walk(directory):
        for fname in sorted(files):
            if not fname.endswith(".npz"):
                continue
            full = os.path.join(base, fname)
            rel = os.path.relpath(full, directory)
            found.append(
                {
                    "file": rel,
                    "name": os.path.splitext(fname)[0],
                    "label": os.path.splitext(fname)[0],
                    "size_mb": round(os.path.getsize(full) / 1e6, 1),
                }
            )
    return {"samples": found, "groups": [], "source": directory}


def _require_model():
    if STATE["bundle"] is None:
        raise HTTPException(
            status_code=503,
            detail=STATE["error"] or "No model is loaded.",
        )
    return STATE["bundle"]


def _predict_in_line(bundle, path, name):
    """Wait for a turn, run the model, and record how long both took.

    Every way this can go wrong ends in a short message for the page and a line
    in the log -- never in a dead server.
    """
    if TELEMETRY.waiting >= MAX_WAITING:
        TELEMETRY.add(name, 503, 0.0, 0.0)
        raise HTTPException(status_code=503, detail="The server is busy. Try again in a moment.")

    arrived = time.perf_counter()
    TELEMETRY.enter_queue()
    PREDICT_LOCK.acquire()
    TELEMETRY.leave_queue()
    started = time.perf_counter()
    status, n_dates = 500, None
    telemetry.reset_gpu_peak()
    try:
        loaded = inference.load_sample(
            path, name=name, fallback_norm=STATE["fallback_norm"]
        )
        n_dates = loaded.n_dates
        result = inference.predict(bundle, loaded)
        status = 200
        return result
    except torch.cuda.OutOfMemoryError:
        # Another program may be using the card. Hand our spare memory back so
        # the next request has a chance.
        torch.cuda.empty_cache()
        status = 503
        raise HTTPException(
            status_code=503,
            detail="The graphics card is out of memory. Close other programs "
            "that use it, or start the server with --device cpu.",
        )
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        status = 400
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        finished = time.perf_counter()
        TELEMETRY.add(
            name,
            status,
            wait_s=started - arrived,
            run_s=finished - started,
            gpu_mb=telemetry.gpu_peak_mb() if bundle.device.type == "cuda" else None,
            n_dates=n_dates,
        )
        PREDICT_LOCK.release()


@app.exception_handler(Exception)
def unexpected(request: Request, exc: Exception):
    """Last safety net: the full trace goes to the log, a short line to the page."""
    LOG.error("%s %s failed", request.method, request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Something went wrong on the server. See logs/cropscope.log."},
    )


@app.get("/api/telemetry")
def telemetry_json():
    payload = TELEMETRY.summary()
    bundle = STATE["bundle"]
    payload["device"] = str(bundle.device) if bundle is not None else None
    return payload


@app.get("/telemetry")
def telemetry_page():
    return FileResponse(os.path.join(STATIC, "telemetry.html"))


@app.post("/api/predict")
def predict(sample: str = Form(default="")):
    bundle = _require_model()

    # Form(...) would answer a missing field with a 422 validation dump; the page
    # only ever shows `detail`, so a plain 400 reads better.
    if not sample.strip():
        raise HTTPException(status_code=400, detail="Send a sample name.")

    path = _resolve_sample(sample)
    name = os.path.splitext(os.path.basename(path))[0]

    payload, maps = _predict_in_line(bundle, path, name)
    token = uuid.uuid4().hex[:16]
    _remember(token, maps)
    payload["token"] = token
    payload["layers"] = sorted(k for k in maps.keys() if k not in EXPORTS)
    payload["exports"] = sorted(k for k in maps.keys() if k in EXPORTS)
    return JSONResponse(payload)


@app.get("/api/map/{token}/{which}.png")
def get_map(token: str, which: str):
    maps = CACHE.get(token)
    if maps is None:
        raise HTTPException(status_code=404, detail="This prediction has expired. Run it again.")
    blob = maps.get(which)
    if blob is None:
        raise HTTPException(status_code=404, detail="No layer named {}".format(which))
    return Response(content=blob, media_type="image/png")


EXPORTS = {
    "fields.csv": "text/csv",
    "fields.geojson": "application/geo+json",
}


@app.get("/api/export/{token}/{name}")
def get_export(token: str, name: str):
    """The field table of the last prediction, as a work list (CSV) or as map
    points a GIS program can open (GeoJSON)."""
    maps = CACHE.get(token)
    if maps is None:
        raise HTTPException(status_code=404, detail="This prediction has expired. Run it again.")
    if name not in EXPORTS or name not in maps:
        raise HTTPException(status_code=404, detail="No export named {}".format(name))
    return Response(
        content=maps[name],
        media_type=EXPORTS[name],
        headers={"Content-Disposition": 'attachment; filename="{}"'.format(name)},
    )


# --------------------------------------------------------------------------- #
#  Static page
# --------------------------------------------------------------------------- #


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--res_dir", default="results", help="Folder holding conf.json and Fold_N/")
    p.add_argument("--fold", default=1, type=int)
    p.add_argument("--weights", default=None, help="Override the checkpoint path")
    p.add_argument("--samples", default=os.path.join(HERE, "samples"))
    p.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", default=8000, type=int)
    p.add_argument(
        "--demo_metrics",
        default=None,
        help="JSON with the scores to show in the top bar instead of the run's test_metrics.json",
    )
    args = p.parse_args()

    if args.demo_metrics:
        with open(args.demo_metrics, "r", encoding="utf-8") as fh:
            STATE["demo_metrics"] = json.load(fh)

    telemetry.setup_logging(os.path.join(ROOT, "logs"))

    STATE["samples_dir"] = os.path.abspath(args.samples)
    STATE["fallback_norm"] = _load_fallback_norm(STATE["samples_dir"])

    try:
        STATE["bundle"] = inference.load_bundle(
            args.res_dir, args.fold, device=args.device, weights=args.weights
        )
        meta = STATE["bundle"].meta
        print(
            "Loaded fold {} on {} -- {:,} parameters".format(
                meta["fold"], meta["device"], meta["n_params"]
            )
        )
    except (FileNotFoundError, RuntimeError, KeyError) as exc:
        # Not fatal. The page still opens and explains what is missing, which is
        # more useful than a stack trace in the terminal.
        STATE["error"] = str(exc)
        LOG.error("model not loaded: %s", exc)
        print("Model not loaded: {}".format(exc))

    print("Samples from {}".format(STATE["samples_dir"]))
    print("Open http://{}:{}".format(args.host, args.port))

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
