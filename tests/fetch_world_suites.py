#!/usr/bin/env python3
"""Download public chess EPD suites into tests/suites/cache/ (not vendored).

Licenses differ by source. Files stay out of git. Failures are skipped.
"""
from __future__ import annotations

import argparse
import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tests" / "suites" / "cache"

# Remote EPDs used as *data*. Do not copy these into the repo.
# Paths checked against Arasan's tests/ directory on GitHub (MIT).
_ARASAN = "https://raw.githubusercontent.com/jdart1/arasan-chess/master/tests"
SUITES = [
    {
        "name": "arasan-wacnew.epd",
        "url": f"{_ARASAN}/wacnew.epd",
        "license": "MIT (Win At Chess via Arasan; cache only)",
    },
    {
        "name": "arasan-bt2630.epd",
        "url": f"{_ARASAN}/bt2630.epd",
        "license": "MIT (Bratko-Kopec 2630 via Arasan; cache only)",
    },
    {
        "name": "arasan-eet.epd",
        "url": f"{_ARASAN}/eet.epd",
        "license": "MIT (Eigenmann Rapid via Arasan; cache only)",
    },
    {
        "name": "arasan-pet.epd",
        "url": f"{_ARASAN}/pet.epd",
        "license": "MIT (Arasan PET; cache only)",
    },
    {
        "name": "arasan-lapuce2.epd",
        "url": f"{_ARASAN}/lapuce2.epd",
        "license": "MIT (La Puce 2 via Arasan; cache only)",
    },
    {
        "name": "arasan-iq4.epd",
        "url": f"{_ARASAN}/iq4.epd",
        "license": "MIT (IQ4 via Arasan; cache only)",
    },
    {
        "name": "arasan-ecmgcp.epd",
        "url": f"{_ARASAN}/ecmgcp.epd",
        "license": "MIT (ECMGCP via Arasan; cache only)",
    },
    {
        "name": "arasan2026.epd",
        "url": f"{_ARASAN}/arasan2026.epd",
        "license": "MIT (Arasan 2026 suite; cache only)",
    },
]


def fetch(url: str, dest: Path, timeout: int = 30) -> None:
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "sable-epd-eval/1.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        data = r.read()
    if len(data) < 40:
        raise RuntimeError(f"too small ({len(data)} bytes)")
    dest.write_bytes(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ns = ap.parse_args()
    if ns.list:
        for s in SUITES:
            print(f"{s['name']}\t{s['url']}\t{s['license']}")
        return 0

    CACHE.mkdir(parents=True, exist_ok=True)
    lines = []
    ok = 0
    for s in SUITES:
        dest = CACHE / s["name"]
        print(f"fetch {s['name']} ...", flush=True)
        try:
            fetch(s["url"], dest)
            n = dest.read_text(errors="replace").count("\n")
            print(f"  {dest.stat().st_size} bytes, {n} lines", flush=True)
            lines.append(f"{s['name']}\t{s['url']}\t{s['license']}\tok")
            ok += 1
        except Exception as e:
            print(f"  skip: {type(e).__name__}: {e}", flush=True)
            lines.append(f"{s['name']}\t{s['url']}\t{s['license']}\tFAIL {e}")
            if dest.exists() and dest.stat().st_size < 40:
                dest.unlink()
    (CACHE / "SOURCES.txt").write_text("\n".join(lines) + "\n")
    print(f"fetched {ok}/{len(SUITES)} -> {CACHE}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
