#!/usr/bin/env python3
"""Print -D flags for a version's parameters: its locked values in src/sgemm_tuned.h, else its
source defaults, optionally with some values replaced and written as another version's macros
(only the macros that version has). With --get, print one value instead.
  tuned_flags.py v6 --set pfa=0,pfb=0
  tuned_flags.py v7 --as v8 --set mr=6,nr=16
  tuned_flags.py v7 --get nr
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import MACRO, VERSIONS, locked_values, source_defaults  # noqa: E402


def values(v):
    c = source_defaults(v, VERSIONS[v][1])
    c.update(locked_values(v) or {})
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("version", choices=sorted(VERSIONS))
    ap.add_argument("--as", dest="target", choices=sorted(VERSIONS))
    ap.add_argument("--set", default="", help="k=v,... with k in " + ",".join(MACRO))
    ap.add_argument("--get", choices=sorted(MACRO))
    a = ap.parse_args()
    c = values(a.version)
    for kv in filter(None, a.set.split(",")):
        k, x = kv.split("=")
        if k not in MACRO:
            ap.error(f"unknown parameter {k}")
        c[k] = int(x)
    if a.get:
        print(c[a.get])
        return
    t = a.target or a.version
    have = source_defaults(t, VERSIONS[t][1])
    print(" ".join(f"-DSGEMM_{t.upper()}_{MACRO[k]}={c[k]}" for k in sorted(c) if k in have))


if __name__ == "__main__":
    main()
