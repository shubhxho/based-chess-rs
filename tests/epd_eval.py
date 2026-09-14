#!/usr/bin/env python3
"""Run a UCI engine against EPD position suites.

Hit-rate on `bm` / `am` / `dm` is not Elo. It is a cheap, repeatable check that
the search still finds the obvious move in positions someone else already named.

    python tests/epd_eval.py ./target/release/sable tests/suites/classic.epd
    python tests/epd_eval.py ENGINE a.epd b.epd --limit "nodes 25000" --out web/evals_last.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]


class Engine:
    def __init__(self, path: str, hash_mb: int = 16):
        self.p = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.wait("uciok")
        self.send(f"setoption name Hash value {hash_mb}")
        self.send("isready")
        self.wait("readyok")

    def send(self, s: str) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, token: str) -> str:
        assert self.p.stdout is not None
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine died")
            if line.startswith(token):
                return line.strip()

    def search(self, fen: str, limit: str) -> tuple[str, int | None, int | None]:
        """Return (uci_move, mate_in_or_none, cp_or_none) from the last info + bestmove."""
        assert self.p.stdout is not None
        last = ("0000", None, None)
        for _attempt in range(2):
            self.send("ucinewgame")
            self.send("isready")
            self.wait("readyok")
            self.send("position fen " + fen)
            self.send("go " + limit)
            mate = None
            cp = None
            while True:
                line = self.p.stdout.readline()
                if not line:
                    raise RuntimeError("engine died during search")
                line = line.strip()
                if line.startswith("info "):
                    parts = line.split()
                    if "mate" in parts:
                        try:
                            mate = int(parts[parts.index("mate") + 1])
                        except (ValueError, IndexError):
                            pass
                    if "cp" in parts:
                        try:
                            cp = int(parts[parts.index("cp") + 1])
                        except (ValueError, IndexError):
                            pass
                elif line.startswith("bestmove "):
                    mv = line.split()[1]
                    last = (mv, mate, cp)
                    if mv != "0000":
                        return last
                    break
        return last

    def quit(self) -> None:
        try:
            self.send("quit")
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()




_OPS = {
    "bm",
    "am",
    "dm",
    "id",
    "c0",
    "c1",
    "c2",
    "c3",
    "c4",
    "c5",
    "c6",
    "c7",
    "c8",
    "c9",
    "ce",
    "pm",
    "pv",
}


def parse_epd_line(line: str) -> dict | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    toks = line.replace(";", " ").split()
    if len(toks) < 4:
        return None
    i = 4
    if len(toks) >= 6 and toks[4] not in _OPS and toks[4].replace("-", "").isdigit():
        nxt = toks[5].lstrip("-")
        if nxt.isdigit():
            i = 6
    fen = " ".join(toks[:4]) + (" " + " ".join(toks[4:i]) if i == 6 else " 0 1")
    rec = {"fen": fen, "bm": [], "am": [], "dm": None, "id": ""}
    k = i
    while k < len(toks):
        op = toks[k]
        if op == "bm":
            k += 1
            while k < len(toks) and toks[k] not in _OPS:
                rec["bm"].append(toks[k].rstrip("+#"))
                k += 1
        elif op == "am":
            k += 1
            while k < len(toks) and toks[k] not in _OPS:
                rec["am"].append(toks[k].rstrip("+#"))
                k += 1
        elif op == "dm" and k + 1 < len(toks):
            try:
                rec["dm"] = int(toks[k + 1])
            except ValueError:
                pass
            k += 2
        elif op == "id" and k + 1 < len(toks):
            rec["id"] = toks[k + 1].strip('"')
            k += 2
            # quoted ids with spaces already split; join until next opcode
            while k < len(toks) and toks[k] not in _OPS:
                rec["id"] += " " + toks[k].strip('"')
                k += 1
        else:
            k += 1
    rec["id"] = rec["id"].strip()
    try:
        board = chess.Board(rec["fen"])
    except ValueError:
        return None
    if not board.is_valid():
        return None
    if rec["dm"] is None and not rec["bm"] and not rec["am"]:
        return None
    return rec


def parse_move(board: chess.Board, tok: str) -> chess.Move | None:
    tok = tok.strip().rstrip("+#")
    try:
        return chess.Move.from_uci(tok)
    except ValueError:
        pass
    try:
        return board.parse_san(tok)
    except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
        return None


def is_pass(rec: dict, uci: str, mate: int | None) -> bool:
    board = chess.Board(rec["fen"])
    try:
        got = chess.Move.from_uci(uci)
    except ValueError:
        return False
    if got not in board.legal_moves:
        return False

    bm = [m for t in rec["bm"] if (m := parse_move(board, t)) is not None]
    am = [m for t in rec["am"] if (m := parse_move(board, t)) is not None]

    if rec["dm"] is not None:
        n = rec["dm"]
        if mate is not None and abs(mate) == n and mate > 0:
            if not bm or got in bm:
                return True
        if n == 1:
            b2 = board.copy()
            b2.push(got)
            if b2.is_checkmate():
                return True
        if bm and got in bm:
            return True
        return False
    if bm:
        return got in bm
    if am:
        return got not in am
    return False


def _worker(args):
    engine_path, hash_mb, limit, recs = args
    eng = Engine(engine_path, hash_mb)
    out = []
    try:
        for rec in recs:
            t0 = time.time()
            try:
                uci, mate, cp = eng.search(rec["fen"], limit)
                ok = is_pass(rec, uci, mate)
                err = None
            except Exception as e:
                uci, mate, cp, ok = "0000", None, None, False
                err = str(e)
            out.append(
                {
                    "id": rec["id"] or rec["fen"],
                    "fen": rec["fen"],
                    "bm": rec["bm"],
                    "am": rec["am"],
                    "dm": rec["dm"],
                    "got": uci,
                    "mate": mate,
                    "cp": cp,
                    "ok": ok,
                    "ms": int((time.time() - t0) * 1000),
                    "error": err,
                }
            )
    finally:
        eng.quit()
    return out


def load_suite(path: Path) -> list[dict]:
    recs = []
    for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        rec = parse_epd_line(line)
        if rec is None:
            continue
        if not rec["id"]:
            rec["id"] = f"{path.name}:{i}"
        recs.append(rec)
    return recs


def run_suite(engine: str, path: Path, limit: str, workers: int, hash_mb: int) -> dict:
    recs = load_suite(path)
    if not recs:
        return {"path": str(path), "solved": 0, "total": 0, "failed": [], "rows": []}
    workers = max(1, min(workers, len(recs)))
    chunks = [recs[i::workers] for i in range(workers)]
    payload = [(engine, hash_mb, limit, ch) for ch in chunks if ch]
    if workers == 1:
        rows = _worker(payload[0])
    else:
        with mp.Pool(len(payload)) as pool:
            parts = pool.map(_worker, payload)
        rows = [r for part in parts for r in part]
    # restore file order
    order = {rec["id"]: i for i, rec in enumerate(recs)}
    rows.sort(key=lambda r: order.get(r["id"], 10**9))
    failed = [r for r in rows if not r["ok"]]
    return {
        "path": str(path),
        "solved": len(rows) - len(failed),
        "total": len(rows),
        "failed": [
            {"id": f["id"], "fen": f["fen"], "got": f["got"], "bm": f["bm"], "dm": f["dm"]}
            for f in failed
        ],
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="optional ENGINE, then one or more .epd files")
    ap.add_argument("--limit", default=os.environ.get("EPD_LIMIT", "nodes 25000"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("EPD_WORKERS", "2")))
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--out", default=os.environ.get("EPD_OUT", ""))
    ap.add_argument("--min-pct", type=float, default=float(os.environ.get("EPD_MIN_PCT", "0")))
    ap.add_argument("--quiet-pass", action="store_true")
    ns = ap.parse_args()

    engine = str(ROOT / "target/release/sable")
    suites: list[Path] = []
    for a in ns.paths:
        p = Path(a)
        if p.suffix.lower() == ".epd":
            if not p.is_file():
                print(f"missing suite: {a}", file=sys.stderr)
                return 2
            suites.append(p)
        elif p.exists():
            engine = str(p)
        else:
            print(f"missing path: {a}", file=sys.stderr)
            return 2

    if not suites:
        bundled = ROOT / "tests/suites/classic.epd"
        if bundled.is_file():
            suites = [bundled]
        else:
            print("no EPD suites given", file=sys.stderr)
            return 2
    if not Path(engine).exists():
        print(f"engine not found: {engine}", file=sys.stderr)
        return 2

    t0 = time.time()
    reports = []
    for s in suites:
        print(f"== {s}  go {ns.limit}  workers {ns.workers}", flush=True)
        rep = run_suite(engine, s, ns.limit, ns.workers, ns.hash)
        reports.append(rep)
        pct = 100.0 * rep["solved"] / rep["total"] if rep["total"] else 0.0
        print(f"   {rep['solved']}/{rep['total']}  {pct:.1f}%", flush=True)
        if not ns.quiet_pass:
            for f in rep["failed"]:
                want = " ".join(f["bm"]) if f["bm"] else f"dm {f['dm']}"
                print(f"   FAIL {f['id']}: got {f['got']} want {want}", flush=True)

    elapsed = time.time() - t0
    solved = sum(r["solved"] for r in reports)
    total = sum(r["total"] for r in reports)
    pct = 100.0 * solved / total if total else 0.0
    print(f"== total {solved}/{total}  {pct:.1f}%  {elapsed:.1f}s", flush=True)

    payload = {
        "engine": os.path.abspath(engine),
        "limit": ns.limit,
        "workers": ns.workers,
        "suites": [
            {
                "path": r["path"],
                "solved": r["solved"],
                "total": r["total"],
                "pct": (100.0 * r["solved"] / r["total"]) if r["total"] else 0.0,
                "failed": r["failed"],
            }
            for r in reports
        ],
        "solved": solved,
        "total": total,
        "pct": pct,
        "seconds": round(elapsed, 2),
    }
    if ns.out:
        outp = Path(ns.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {outp}", flush=True)

    if ns.min_pct > 0 and total >= 10 and pct + 1e-9 < ns.min_pct:
        print(f"below --min-pct {ns.min_pct}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    sys.exit(main())
