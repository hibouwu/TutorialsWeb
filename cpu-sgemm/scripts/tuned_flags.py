#!/usr/bin/env python3
"""Print -D flags for a version's parameters: its locked values in src/sgemm_tuned.h, else its
source defaults, optionally with some values replaced and written as another version's macros
(only the macros that version has). With --get, print one value instead; with --params, the
`params` string the built kernel must report (the control scripts check it). The resulting values
are checked against the kernel's limits (scripts/search.py problems()); an impossible set exits 2.
  tuned_flags.py v6 --set pfa=0,pfb=0
  tuned_flags.py v7 --as v8 --set mr=6,nr=16
  tuned_flags.py v7 --get nr
  tuned_flags.py v2b --get bs        (v2: SGEMM_V2_BS, v2b: SGEMM_V2B_BS)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import (MACRO, VERSIONS, locked_values, params_str, problems,  # noqa: E402
                    source_defaults, ver_key)


def values(v):
    c = source_defaults(v, VERSIONS[v][1])
    c.update(locked_values(v) or {})
    return c


def main():
    versions = sorted(VERSIONS, key=ver_key)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("version", choices=versions)
    ap.add_argument("--as", dest="target", choices=versions)
    ap.add_argument("--set", default="", help="k=v,... with k in " + ",".join(MACRO))
    ap.add_argument("--get", choices=sorted(MACRO))
    ap.add_argument("--params", action="store_true", help="print the expected `params` string")
    a = ap.parse_args()
    c = values(a.version)
    t = a.target or a.version
    have = source_defaults(t, VERSIONS[t][1])
    for kv in filter(None, a.set.split(",")):
        if "=" not in kv:
            ap.error(f"expected k=v, got {kv!r}")
        k, x = kv.split("=", 1)
        if k not in MACRO:
            ap.error(f"unknown parameter {k}")
        if k not in have:
            ap.error(f"{t} does not support parameter {k}")
        try:
            c[k] = int(x)
        except ValueError:
            ap.error(f"{k}={x!r} is not an integer")
    # The target's own values (locked, else defaults) as the base, so every parameter the
    # target has is present even when the source version lacks it (v4 --as v6: no prefetch).
    out = {**values(t), **{k: c[k] for k in c if k in have}}
    bad = problems(out, VERSIONS[t][2])
    if bad:
        ap.error(f"{t} cannot take these values: {'; '.join(bad)}")
    if a.params:
        print(params_str(t, out))
        return
    if a.get:
        if a.get not in c:
            ap.error(f"{a.version} does not have parameter {a.get}")
        print(c[a.get])
        return
    mv = t.upper()
    print(" ".join(f"-DSGEMM_{mv}_{MACRO[k]}={out[k]}" for k in sorted(out)))


if __name__ == "__main__":
    main()
