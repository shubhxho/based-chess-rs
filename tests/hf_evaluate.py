#!/usr/bin/env python3
"""Score the engine with Hugging Face Evaluate, plus a Stockfish agreement check.

`evaluate.load("accuracy")` is an NLP-shaped metric. Chess is not GLUE. We use
it only as a reproducible 0/1 aggregator on EPD hits and on whether Sable's
move matches Stockfish's move at the same node budget. That is not a Hub
leaderboard submission (MTEB, GAIA, OpenVLM, ASR, LLM-Perf do not rank UCI
engines) and it is not Elo.

    .venv/bin/python tests/hf_evaluate.py
    .venv/bin/python tests/hf_evaluate.py --limit "nodes 20000" --out web/hf_evaluate.json
"""
from __future__ import annotations

import importlib.util
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("epd_eval", ROOT / "tests" / "epd_eval.py")
_epd = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_epd)
Engine, is_pass, load_suite = _epd.Engine, _epd.is_pass, _epd.load_suite

try:
    import evaluate
except ImportError:
    evaluate = None


def hf_accuracy(preds, refs) -> dict:
    n = len(refs) or 1
    local = sum(int(a == b) for a, b in zip(preds, refs)) / n
    if evaluate is None:
        return {"accuracy": local, "library": None}
    try:
        metric = evaluate.load("accuracy")
        out = metric.compute(predictions=preds, references=refs)
        out["library"] = "evaluate"
        out["metric"] = "accuracy"
        return out
    except Exception as e:
        return {"accuracy": local, "library": "evaluate-fallback", "error": f"{type(e).__name__}: {e}"}


def run_engine(path: str, recs: list[dict], limit: str) -> list[dict]:
    eng = Engine(path)
    rows = []
    try:
        for rec in recs:
            uci, mate, cp = eng.search(rec["fen"], limit)
            rows.append(
                {
                    "id": rec["id"],
                    "fen": rec["fen"],
                    "got": uci,
                    "ok": is_pass(rec, uci, mate),
                    "mate": mate,
                    "cp": cp,
                }
            )
    finally:
        eng.quit()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", default=str(ROOT / "target/release/sable"))
    ap.add_argument("--stockfish", default=os.environ.get("STOCKFISH", "stockfish"))
    ap.add_argument("--limit", default=os.environ.get("EPD_LIMIT", "nodes 20000"))
    ap.add_argument(
        "--suites",
        nargs="*",
        default=["tests/suites/classic.epd", "tests/suites/strategic.epd"],
    )
    ap.add_argument("--out", default=str(ROOT / "web" / "hf_evaluate.json"))
    ns = ap.parse_args()

    recs = []
    for s in ns.suites:
        p = Path(s)
        if not p.is_file():
            print(f"skip missing {p}", flush=True)
            continue
        recs.extend(load_suite(p))
    if not recs:
        print("no positions", file=sys.stderr)
        return 2
    if not Path(ns.engine).exists():
        print(f"engine not found: {ns.engine}", file=sys.stderr)
        return 2

    t0 = time.time()
    ours = run_engine(ns.engine, recs, ns.limit)
    epd_preds = [int(r["ok"]) for r in ours]
    epd_refs = [1] * len(ours)
    epd_acc = hf_accuracy(epd_preds, epd_refs)

    sf_path = shutil.which(ns.stockfish) if not os.path.isabs(ns.stockfish) else ns.stockfish
    sf_acc = None
    sf_rows = []
    if sf_path and Path(sf_path).exists():
        print(f"== stockfish {sf_path}  {ns.limit}", flush=True)
        theirs = run_engine(sf_path, recs, ns.limit)
        agree = [int(a["got"] == b["got"] and a["got"] != "0000") for a, b in zip(ours, theirs)]
        sf_acc = hf_accuracy(agree, [1] * len(agree))
        for a, b, ok in zip(ours, theirs, agree):
            sf_rows.append({"id": a["id"], "sable": a["got"], "sf": b["got"], "agree": bool(ok)})
        print(
            f"   SF agreement {sum(agree)}/{len(agree)}  "
            f"evaluate.accuracy={sf_acc.get('accuracy')}",
            flush=True,
        )
    else:
        print("stockfish not on PATH; EPD accuracy only", flush=True)

    elapsed = time.time() - t0
    report = {
        "task": "chess-epd-bestmove",
        "note": (
            "Hugging Face Evaluate accuracy over EPD hits and optional Stockfish "
            "move agreement. Not a Hub community leaderboard. Not Elo."
        ),
        "evaluate_version": getattr(evaluate, "__version__", None),
        "engine": os.path.abspath(ns.engine),
        "limit": ns.limit,
        "n": len(ours),
        "epd": {
            "solved": sum(epd_preds),
            "total": len(epd_preds),
            **epd_acc,
        },
        "stockfish": None
        if sf_acc is None
        else {
            "bin": sf_path,
            "agree": sum(r["agree"] for r in sf_rows),
            "total": len(sf_rows),
            **sf_acc,
        },
        "seconds": round(elapsed, 2),
        "disagreements": [r for r in sf_rows if not r["agree"]][:40],
    }
    print(
        f"== EPD {report['epd']['solved']}/{report['epd']['total']}  "
        f"evaluate.accuracy={report['epd'].get('accuracy')}  {elapsed:.1f}s",
        flush=True,
    )
    outp = Path(ns.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {outp}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
