#!/usr/bin/env python3
"""Structured full-factorial parameter sweep & transactional resume engine.

Aligned with TONIGHT_7H_EXPERIMENT_PLAN.md §3:
  --mode 1t : Single-core structured sweep for v5..v9 (Stage A shape screening -> Stage B_seed ->
              Stage B_grid 3D factorial -> Stage B_slice 6x6 MCxNC -> Stage B_final ->
              Stage C_pf 5x5 prefetch -> Stage D 8-round lock).
  --mode mt : Multi-core thread-aware sweep for v10..v13 (Stage MA_shape -> Stage MB 7x6 MCxNC
              across 8T_8p0, 8T_4p4, 16T_8p8 -> Stage MC_pf -> Stage MD 8-round lock).

Defensive guarantees:
  - Strict search/holdout size disjointness assertion on startup.
  - Uses Ninja generator when available so single-source -D flags rebuild only the target file.
  - Content-addressed build/verify cache (includes file digests, flags, binary sha256, and mode).
  - Transactional per-stage attempts committed atomically to CSV/checkpoint.json/results.md.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search as S  # noqa: E402

HOLDOUT_1T = {"384", "511", "513", "768", "1023", "1025", "1536"}
HOLDOUT_MT = {"384", "768", "1023", "1025", "1536", "2560", "3840"}

TOPOLOGIES = {
    "8T_8p0": (8, "0-7"),
    "8T_4p4": (8, "0-3,8-11"),
    "16T_8p8": (16, "0-15"),
}

MT_SCENARIOS = [
    ("v10", "8T_8p0"),
    ("v10", "16T_8p8"),
    ("v11", "8T_8p0"),
    ("v11", "16T_8p8"),
    ("v12", "8T_8p0"),
    ("v12", "8T_4p4"),
    ("v12", "16T_8p8"),
    ("v13", "8T_8p0"),
    ("v13", "8T_4p4"),
    ("v13", "16T_8p8"),
]

NC_SLICE_1T = [256, 384, 512, 768, 1024, 1536]
NC_SLICE_V56 = [256, 384, 512, 768, 1024, 2048]
NC_SLICE_V9 = [256, 384, 480, 768, 1024, 1536]
NC_MT_GRID = [256, 384, 512, 768, 1024, 1536]

MT_MA_SHAPES = [(8, 32), (10, 32), (12, 32), (16, 16)]
MT_MA_KCS = [128, 160, 256]

MT_PREFETCH_CANDS = [
    (0, 0, 0, 0, 0),
    (1, 1, 1, 1, 0),
    (2, 2, 1, 1, 0),
    (3, 3, 1, 1, 0),
    (2, 2, 0, 0, 0),
    (1, 2, 1, 1, 0),
    (2, 1, 1, 1, 0),
    (2, 2, 2, 2, 0),
    (2, 2, 1, 1, 1),
]

OBJ_FIELDS = [
    "stage", "version", "topology", "threads", "cpus", "round", "position",
    "params", "mr", "nr", "mc", "nc", "kc",
    "pfa", "pfb", "pka", "pkb", "pfc", "fence",
    "objective_gflops", "min_freq_ratio", "sizes", "per_size_gflops",
]
CAND_FIELDS = ["version", "params", "stage", "flags", "build", "verify"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd_timeout(cmd: list[str], timeout_s: int, stdout=None, stderr=None,
                    env: dict | None = None) -> int:
    """Run subprocess in its own process group with a hard timeout."""
    proc = subprocess.Popen(
        cmd, stdout=stdout, stderr=stderr, env=env, start_new_session=True,
    )
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return 124


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs_digest(ver: str, src: str) -> str:
    paths = [
        Path("CMakeLists.txt"),
        Path("include/sgemm.h"),
        Path("src/runtime.h"),
        Path("src/sgemm_tuned.h"),
        Path("src/registry.c"),
        Path("src/workspace.c"),
        Path("src") / src,
    ]
    if ver == "v9":
        paths.append(Path("src/v9_avx512_kernel.S"))
    h = hashlib.sha256()
    for p in paths:
        h.update(p.as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes() if p.exists() else b"")
    return h.hexdigest()[:16]


def git_head_and_status() -> tuple[str, str]:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        diff_h = hashlib.sha256(
            subprocess.check_output(["git", "status", "--porcelain", "--", "src", "CMakeLists.txt"])
        ).hexdigest()[:12]
        return head, diff_h
    except Exception:
        return "unknown", "unknown"


def clean_child_env() -> dict[str, str]:
    env = os.environ.copy()
    for k in ("OPENBLAS_CORETYPE", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "GOTO_NUM_THREADS"):
        env.pop(k, None)
    env.update({"OMP_DYNAMIC": "false", "OMP_PLACES": "cores", "OMP_PROC_BIND": "close"})
    return env


def distinct_mc_grid(mr: int, nr: int, count: int) -> list[int]:
    """Return `count` strictly increasing valid MC multiples of `mr` covering task/L1d range."""
    if count == 7:
        targets = [mr, max(2 * mr, 24), 48, 72, 96, 144, 192]
        if mr == 10:
            targets = [20, 40, 60, 80, 100, 140, 180]
        elif mr in (8, 16):
            targets = [max(mr, 16), 32, 48, 64, 96, 128, 192]
        elif mr == 12:
            targets = [12, 24, 48, 72, 96, 144, 192]
    elif count == 6:
        if nr == 32 or mr >= 14:
            targets = [max(2 * mr, 24), 48, 72, 96, 144, 192]
        else:
            targets = [48, 64, 96, 128, 160, 192]
    else:
        if nr == 32 or mr >= 14:
            targets = [max(2 * mr, 24), 48, 96, 144, 192]
        else:
            targets = [48, 64, 96, 144, 192]

    out = []
    prev = 0
    for t in targets:
        val = S.round_to(t, mr)
        if val <= prev:
            val = prev + mr
        out.append(val)
        prev = val
    return out[:count]


def assert_disjoint_sizes(sizes: list[str], holdout: set[str], label: str) -> None:
    overlap = sorted(set(sizes) & holdout, key=int)
    if overlap:
        sys.exit(f"{label}: search sizes {sizes} intersect holdout set on {overlap}")


class SweepEngine:
    def __init__(self, args: argparse.Namespace) -> None:
        self.a = args
        self.out = Path(args.out)
        self.work = Path(args.work)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "runs").mkdir(parents=True, exist_ok=True)
        (self.out / "attempts").mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)

        self.use_ninja = shutil.which("ninja") is not None
        self.obj_path = self.out / "objectives.csv"
        self.cand_path = self.out / "candidates.csv"
        self.raw_path = self.out / "raw.csv"
        self.ckpt_path = self.out / "checkpoint.json"
        self.manifest = self._build_manifest()
        self.ckpt = self._load_or_init_checkpoint()

        self.built_cache: dict[tuple[str, str], Path | None] = {}
        self.verified_topos: set[tuple[str, str, int, str]] = set()
        self.failed_topos: set[tuple[str, str, int, str]] = set()
        self.cmake_ready: set[str] = set()
        self.notes: list[str] = list(self.ckpt.get("notes", []))

        self._init_committed_files()

    def _build_manifest(self) -> dict:
        head, diff_h = git_head_and_status()
        return {
            "mode": self.a.mode,
            "version": self.a.version or "",
            "versions": self.a.versions,
            "quick": bool(self.a.quick),
            "core": self.a.core,
            "host": socket.gethostname(),
            "seed": self.a.seed,
            "git_head": head,
            "git_diff": diff_h,
        }

    def _init_committed_files(self) -> None:
        if self.a.resume and self.obj_path.exists() and self.cand_path.exists():
            return
        with self.obj_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(OBJ_FIELDS)
        with self.cand_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CAND_FIELDS)

    def _load_or_init_checkpoint(self) -> dict:
        if self.a.resume and self.ckpt_path.exists():
            data = json.loads(self.ckpt_path.read_text(encoding="utf-8"))
            prev_m = data.get("manifest", {})
            for field in ("mode", "version", "versions", "quick", "core", "host"):
                if prev_m.get(field) != self.manifest.get(field):
                    sys.exit(
                        f"--resume rejected: checkpoint {field}={prev_m.get(field)!r} "
                        f"!= current {self.manifest.get(field)!r}"
                    )
            return data
        return {
            "manifest": self.manifest,
            "completed": {},
            "stage_order": [],
            "stage_specs": {},
            "notes": [],
            "meta": {},
        }

    def save_checkpoint(self) -> None:
        self.ckpt["notes"] = self.notes
        tmp = self.ckpt_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.ckpt, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.ckpt_path)

    def _regenerate_results_md(self) -> None:
        lines = [
            f"# Sweep Summary ({self.a.mode}: {self.a.version or self.a.versions})",
            "",
            f"- quick={int(self.a.quick)} seed={self.a.seed} host={self.manifest['host']}",
        ]
        for st in self.ckpt.get("stage_order", []):
            spec = self.ckpt["stage_specs"].get(st, {})
            results = self.ckpt["completed"].get(st, [])
            if not results:
                continue
            ver, topo = spec.get("version", ""), spec.get("topology", "")
            best = results[0]["median_gflops"]
            lines += [
                f"\n## Stage {st} ({ver}, {topo})\n",
                "| rank | params | median GFLOPS | vs best |",
                "| ---: | :--- | ---: | ---: |",
            ]
            for idx, r in enumerate(results[:20], 1):
                med = r["median_gflops"]
                lines.append(f"| {idx} | `{r['params']}` | {med:.2f} | {100 * (med / best - 1):+.2f}% |")
            if len(results) > 20:
                lines.append(f"| ... | ({len(results)} candidates total) | ... | ... |")
        tmp = self.out / "results.md.tmp"
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, self.out / "results.md")

    # ---- candidate & build helpers -------------------------------------------------------
    def make_key(self, ver: str, cand: dict) -> str | None:
        _, _, lanes, shapes, _ = S.VERSIONS[ver]
        if not S.valid(cand, lanes):
            return None
        if shapes and (cand["mr"], cand["nr"]) not in shapes:
            return None
        return S.params_str(ver, cand)

    def flags_for(self, ver: str, cand: dict) -> str:
        mv = ver.upper()
        return " ".join(f"-DSGEMM_{mv}_{S.MACRO[p]}={cand[p]}" for p in sorted(cand))

    def ensure_built(self, ver: str, cand: dict, stage: str,
                     threads: int, cpus: str, cand_rows: list[list]) -> Path | None:
        key = S.params_str(ver, cand)
        cache_id = (ver, key)
        topo_id = (ver, key, threads, cpus)
        if topo_id in self.failed_topos:
            return None

        impl, src, _, _, _ = S.VERSIONS[ver]
        flags = self.flags_for(ver, cand)
        src_dig = inputs_digest(ver, src)
        digest = hashlib.sha256(f"{ver}|{src}|{src_dig}|{flags}".encode()).hexdigest()[:14]
        bin_dir = self.work / "bin" / f"{ver}_{digest}"

        if cache_id in self.built_cache:
            d = self.built_cache[cache_id]
            if d is None:
                return None
            if d.exists():
                return d if self._verify_topo(ver, impl, key, d, threads, cpus) else None

        if bin_dir.exists() and (bin_dir / "bench").exists() and (bin_dir / "verify").exists():
            self.built_cache[cache_id] = bin_dir
            return bin_dir if self._verify_topo(ver, impl, key, bin_dir, threads, cpus) else None

        cmake_dir = self.work / f"cmake_{ver}"
        log(f"build  [{ver}] {key}")
        gen_flag = ["-G", "Ninja"] if self.use_ninja else []
        with (self.out / "build.log").open("a", encoding="utf-8") as bf:
            bf.write(f"\n### {ver} {key} (digest={digest})\n### {flags}\n")
            bf.flush()
            ok = True
            if ver not in self.cmake_ready:
                rc = run_cmd_timeout(
                    ["cmake", *gen_flag, "-S", ".", "-B", str(cmake_dir),
                     "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_FLAGS=",
                     "-DSGEMM_ENABLE_V13_ASM_CTRL=OFF"],
                    180, stdout=bf, stderr=bf,
                )
                ok = rc == 0
                if ok:
                    self.cmake_ready.add(ver)
            if ok:
                rc = run_cmd_timeout(
                    ["cmake", "-S", ".", "-B", str(cmake_dir),
                     f"-DSGEMM_TUNE_SRC=src/{src}", f"-DSGEMM_TUNE_DEFS={flags}"],
                    180, stdout=bf, stderr=bf,
                )
                ok = rc == 0
            if ok:
                rc = run_cmd_timeout(
                    ["cmake", "--build", str(cmake_dir), "-j", "--target", "bench", "verify"],
                    180, stdout=bf, stderr=bf,
                )
                ok = rc == 0

        verified = False
        if ok:
            tmp_dir = self.work / "bin" / f"{ver}_{digest}.tmp.{os.getpid()}"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            for prog in ("bench", "verify"):
                shutil.copy2(cmake_dir / prog, tmp_dir / prog)
            shutil.rmtree(bin_dir, ignore_errors=True)
            os.replace(tmp_dir, bin_dir)
            verified = self._verify_topo(ver, impl, key, bin_dir, threads, cpus)
            self.built_cache[cache_id] = bin_dir
        else:
            self.built_cache[cache_id] = None
            self.notes.append(f"build failed: {ver} {key}")
            log(f"BUILD FAILED [{ver}] {key}")

        cand_rows.append([ver, key, stage, flags, int(ok), int(verified)])
        return bin_dir if (ok and verified) else None

    def _verify_topo(self, ver: str, impl: str, key: str, bin_dir: Path,
                     threads: int, cpus: str) -> bool:
        vtag = (ver, key, threads, cpus)
        if vtag in self.verified_topos:
            return True
        if vtag in self.failed_topos:
            return False

        v_mode = "quick" if self.a.quick else "full"
        v_sha = file_sha256(bin_dir / "verify")[:12]
        stamp = bin_dir / f"verified_{threads}_{cpus.replace(',', '_')}_{v_mode}_{v_sha}.ok"
        if stamp.exists():
            self.verified_topos.add(vtag)
            return True

        env = clean_child_env()
        size_batches = [["--sizes", "1,7,63,64,65,257,513"]] if self.a.quick else [
            [], ["--sizes", "1023,1025"]
        ]
        ok = True
        with (self.out / "verify.log").open("a", encoding="utf-8") as vf:
            vf.write(f"\n### {ver} {key} T={threads} cpus={cpus} mode={v_mode}\n")
            vf.flush()
            for extra in size_batches:
                rc = run_cmd_timeout(
                    ["taskset", "-c", cpus, str(bin_dir / "verify"),
                     "--impl", impl, "--threads", str(threads), *extra],
                    180, stdout=vf, stderr=vf, env=env,
                )
                ok = ok and (rc == 0)
        if ok:
            stamp.write_text("ok\n", encoding="utf-8")
            self.verified_topos.add(vtag)
        else:
            self.failed_topos.add(vtag)
            self.notes.append(f"verify FAILED: {ver} {key} T={threads} cpus={cpus}")
            log(f"VERIFY FAILED [{ver}] {key} T={threads} cpus={cpus}")
        return ok

    def cleanup_version_bins(self, ver: str) -> None:
        bin_root = self.work / "bin"
        if bin_root.exists():
            for d in bin_root.glob(f"{ver}_*"):
                shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(self.work / f"cmake_{ver}", ignore_errors=True)
        self.cmake_ready.discard(ver)
        for k in [ck for ck in self.built_cache if ck[0] == ver]:
            del self.built_cache[k]

    # ---- transactional stage execution ---------------------------------------------------
    def _run_one(self, ver: str, topo: str, threads: int, cpus: str,
                 stage: str, rnd: int, pos: int, cand: dict, bin_dir: Path,
                 sizes: list[str], bench_args: list[str], attempt_dir: Path,
                 obj_rows: list[list]) -> float | None:
        impl = S.VERSIONS[ver][0]
        key = S.params_str(ver, cand)
        order = sizes if (rnd % 2 == 1) else sizes[::-1]
        tag = f"{stage}-r{rnd}-{pos:03d}"
        csv_path = attempt_dir / "runs" / f"{tag}.csv"
        raw_path = attempt_dir / "raw.csv"
        env = clean_child_env()
        cmd = [
            "taskset", "-c", cpus, str(bin_dir / "bench"),
            "--impl", impl, "--sizes", ",".join(order), "--threads", str(threads),
            *bench_args, "--session", f"sweep-{ver}-{topo}-{tag}",
            "--csv", str(csv_path), "--raw", str(raw_path),
        ]
        with (self.out / "bench.log").open("a", encoding="utf-8") as bf:
            bf.write(f"\n### {tag} {ver} {topo} {key}\n")
            bf.flush()
            rc = run_cmd_timeout(cmd, 300, stdout=bf, stderr=bf, env=env)
        if rc != 0:
            self.notes.append(f"bench exit {rc}: {stage} {ver} {topo} {key}")
            log(f"BENCH FAILED (rc={rc}) {stage} {ver} {topo} {key}")
            return None

        rows = list(csv.DictReader(csv_path.open(newline="", encoding="utf-8")))
        if {r["params"] for r in rows} != {key}:
            sys.exit(f"{tag}: bench params { {r['params'] for r in rows} } != expected {key!r}")
        if {int(r["threads"]) for r in rows} != {threads}:
            sys.exit(f"{tag}: bench threads mismatch")

        g = {r["N"]: float(r["gflops"]) for r in rows}
        if len(rows) != len(sizes) or sorted(g) != sorted(sizes) or not all(
                math.isfinite(x) and x > 0 for x in g.values()):
            self.notes.append(f"incomplete GFLOPS: {stage} {ver} {key}")
            return None

        obj = math.exp(statistics.fmean(math.log(g[n]) for n in sizes))
        fr = [float(r["freq_ratio"]) for r in rows if r["freq_ratio"] not in ("", "nan")]
        min_fr = min(fr) if fr else float("nan")
        if fr and min_fr < 0.99:
            self.notes.append(f"freq_ratio {min_fr:.3f} < 0.99: {stage} {ver} {topo} {key}")

        obj_rows.append([
            stage, ver, topo, threads, cpus, rnd, pos, key,
            cand.get("mr", ""), cand.get("nr", ""), cand.get("mc", ""),
            cand.get("nc", ""), cand.get("kc", ""),
            cand.get("pfa", ""), cand.get("pfb", ""), cand.get("pka", ""),
            cand.get("pkb", ""), cand.get("pfc", ""), cand.get("fence", ""),
            f"{obj:.6f}", f"{min_fr:.4f}" if math.isfinite(min_fr) else "nan",
            ";".join(sizes), ";".join(f"{g[n]:.4f}" for n in sizes),
        ])
        return obj

    def _commit_stage(self, stage: str, ver: str, topo: str, threads: int,
                      rounds: int, expected_cands: int, results: list[dict],
                      attempt_dir: Path, obj_rows: list[list], cand_rows: list[list]) -> None:
        # 1. Move run CSVs & append raw rows
        for rf in (attempt_dir / "runs").glob("*.csv"):
            shutil.move(str(rf), str(self.out / "runs" / rf.name))
        att_raw = attempt_dir / "raw.csv"
        if att_raw.exists():
            lines = att_raw.read_text(encoding="utf-8").splitlines(keepends=True)
            if not self.raw_path.exists():
                with self.raw_path.open("w", encoding="utf-8") as out_f:
                    out_f.writelines(lines)
            elif len(lines) > 1:
                with self.raw_path.open("a", encoding="utf-8") as out_f:
                    out_f.writelines(lines[1:])

        # 2. Append staged objectives & candidate logs atomically
        with self.obj_path.open("a", newline="", encoding="utf-8") as of:
            csv.writer(of).writerows(obj_rows)
        with self.cand_path.open("a", newline="", encoding="utf-8") as cf:
            csv.writer(cf).writerows(cand_rows)

        # 3. Record stage in checkpoint & regenerate results.md
        if stage not in self.ckpt["stage_order"]:
            self.ckpt["stage_order"].append(stage)
        self.ckpt["stage_specs"][stage] = {
            "version": ver,
            "topology": topo,
            "threads": threads,
            "rounds": rounds,
            "expected_cands": expected_cands,
            "completed_cands": len(results),
        }
        self.ckpt["completed"][stage] = results
        self.save_checkpoint()
        self._regenerate_results_md()
        shutil.rmtree(attempt_dir, ignore_errors=True)

    def run_stage(self, stage: str, ver: str, topo: str, threads: int, cpus: str,
                  cands_by_key: dict[str, dict], rounds: int, sizes: list[str],
                  bench_args: list[str], required_keys: tuple[str, ...] = ()) -> list[dict]:
        """Execute or resume one stage atomically; returns ranked result dicts."""
        if stage in self.ckpt["completed"]:
            log(f"resume {stage}: using committed checkpoint")
            return self.ckpt["completed"][stage]

        attempt_dir = self.out / "attempts" / stage
        shutil.rmtree(attempt_dir, ignore_errors=True)
        (attempt_dir / "runs").mkdir(parents=True, exist_ok=True)

        if self.a.quick:
            req_set = set(required_keys)
            keys = [k for k in cands_by_key if k in req_set]
            for k in cands_by_key:
                if k not in req_set and len(keys) < 4:
                    keys.append(k)
        else:
            keys = list(cands_by_key.keys())

        cand_rows: list[list] = []
        built: dict[str, Path] = {}
        for k in keys:
            d = self.ensure_built(ver, cands_by_key[k], stage, threads, cpus, cand_rows)
            if d is not None:
                built[k] = d
            elif k in required_keys:
                sys.exit(f"stage {stage}: required candidate {k} failed build/verify")

        active_keys = [k for k in keys if k in built]
        if not active_keys:
            sys.exit(f"stage {stage}: no valid built candidates")

        stage_seed = int.from_bytes(
            hashlib.sha256(f"{self.a.seed}|{stage}".encode()).digest()[:8], "little"
        )
        rng = random.Random(stage_seed)

        log(f"stage {stage} [{ver} {topo}]: {len(active_keys)} candidates x {rounds} rounds ({len(sizes)} sizes)")
        scores: dict[str, list[float]] = {k: [] for k in active_keys}
        obj_rows: list[list] = []
        for rnd in range(1, rounds + 1):
            order = active_keys[:]
            rng.shuffle(order)
            for pos, k in enumerate(order):
                val = self._run_one(ver, topo, threads, cpus, stage, rnd, pos,
                                    cands_by_key[k], built[k], sizes, bench_args,
                                    attempt_dir, obj_rows)
                if val is not None:
                    scores[k].append(val)
                elif k in required_keys:
                    sys.exit(f"stage {stage}: required candidate {k} failed round {rnd}/{rounds}")
            log(f"stage {stage}: round {rnd}/{rounds} done")

        valid_keys = [k for k in active_keys if len(scores[k]) == rounds]
        if not valid_keys:
            sys.exit(f"stage {stage}: no candidate completed all {rounds} rounds")

        results = []
        for k in valid_keys:
            results.append({
                "params": k,
                "cand": cands_by_key[k],
                "median_gflops": statistics.median(scores[k]),
                "rounds": scores[k],
            })
        results.sort(key=lambda r: -r["median_gflops"])

        self._commit_stage(stage, ver, topo, threads, rounds, len(keys),
                           results, attempt_dir, obj_rows, cand_rows)
        return results

    # ---- single-core sweep (v5..v9) ------------------------------------------------------
    def _base_cands(self, ver: str) -> dict[str, dict]:
        _, src, _, _, switches = S.VERSIONS[ver]
        default = S.source_defaults(ver, src)
        out: dict[str, dict] = {}
        for d in [dict(default)]:
            k = self.make_key(ver, d)
            if k:
                out[k] = d
        locked = S.locked_values(ver)
        if locked:
            d = dict(default, **locked)
            k = self.make_key(ver, d)
            if k:
                out[k] = d
        prev = S.PREV_VERSION.get(ver)
        prev_locked = S.locked_values(prev) if prev else None
        if prev_locked:
            inherited = {
                **default,
                **{k: v for k, v in prev_locked.items()
                   if k in default and (k not in S.SWITCH_VALUES or k in switches)},
            }
            cands = [inherited]
            if all(p in switches for p in S.PF):
                cands.append({**inherited, **{p: 0 for p in S.PF}})
            for cand in cands:
                k = self.make_key(ver, cand)
                if k:
                    out[k] = cand
        return out

    def run_1t(self, ver: str) -> None:
        a = self.a
        _, src, lanes, shapes, switches = S.VERSIONS[ver]
        default = S.source_defaults(ver, src)
        sizes_5 = ["128", "256"] if a.quick else ["128", "256", "512", "1024", "2048"]
        sizes_7 = ["128", "256"] if a.quick else ["128", "256", "512", "769", "1024", "1280", "2048"]
        assert_disjoint_sizes(sizes_5, HOLDOUT_1T, f"{ver} sizes_5")
        assert_disjoint_sizes(sizes_7, HOLDOUT_1T, f"{ver} sizes_7 (Stage A)")

        r_grid = 1 if a.quick else 2
        r_4 = 1 if a.quick else 4
        r_d = 2 if a.quick else 8
        b_grid = ["--blocks", "1", "--warmup", "1" if a.quick else "2",
                  "--reps", "2" if a.quick else "6", "--max-seconds", "30"]
        b_final = ["--blocks", "1", "--warmup", "1" if a.quick else "2",
                   "--reps", "3" if a.quick else "10", "--max-seconds", "30"]

        cands_for_d: list[dict] = []

        if ver in ("v5", "v6", "v9"):
            mr, nr = shapes[0]
            if ver == "v5":
                kcs = [192, 256, 384, 512, 768, 1024]
                mcs = [64, 96, 128, 160, 192]
                ncs = [512, 1024, 2048]
                nc_slice = NC_SLICE_V56
                mc_slice = [48, 64, 96, 128, 160, 192]
            elif ver == "v6":
                kcs = [256, 384, 512, 768, 1024]
                mcs = [64, 96, 128, 160, 192]
                ncs = [512, 1024, 2048]
                nc_slice = NC_SLICE_V56
                mc_slice = [48, 64, 96, 128, 160, 192]
            else:  # v9
                kcs = [96, 128, 160, 192, 256]
                mcs = [48, 72, 96, 144, 192]
                ncs = [480, 768, 1536]
                nc_slice = NC_SLICE_V9
                mc_slice = [24, 48, 72, 96, 144, 192]

            # Pure Cartesian cube so H2 heatmaps have 0 off-grid NA axes; base seeds compete in B_final.
            seeds = self._base_cands(ver)
            res_seed = self.run_stage("B_seed", ver, "1T", 1, a.core, seeds, r_grid, sizes_5, b_grid)

            grid: dict[str, dict] = {}
            for kc in kcs:
                for mc in mcs:
                    for nc in ncs:
                        c = dict(default, mr=mr, nr=nr, mc=mc, nc=nc, kc=kc)
                        k = self.make_key(ver, c)
                        if k:
                            grid[k] = c
            res_grid = self.run_stage("B_grid", ver, "1T", 1, a.core, grid, r_grid, sizes_5, b_grid)
            best_grid = res_grid[0]["cand"]
            kc_star = best_grid["kc"]

            slice_cands: dict[str, dict] = {}
            for mc in mc_slice:
                for nc in nc_slice:
                    c = dict(best_grid, mc=mc, nc=nc, kc=kc_star)
                    k = self.make_key(ver, c)
                    if k:
                        slice_cands[k] = c
            res_slice = self.run_stage(f"B_slice_{mr}x{nr}", ver, "1T", 1, a.core,
                                       slice_cands, r_grid, sizes_5, b_grid)

            comp_dict: dict[str, dict] = {}
            for c in (res_seed[0]["cand"], best_grid, res_slice[0]["cand"]):
                comp_dict[S.params_str(ver, c)] = c
            if len(comp_dict) > 1:
                res_bf = self.run_stage("B_final", ver, "1T", 1, a.core, comp_dict, r_4, sizes_5, b_grid,
                                        required_keys=tuple(comp_dict.keys()))
                c0_cand = res_bf[0]["cand"]
                cands_for_d = [r["cand"] for r in res_bf]
            else:
                c0_cand = res_slice[0]["cand"]
                cands_for_d = [r["cand"] for r in res_slice[:4]]

            if switches:
                res_c = self._run_prefetch_stage("C_pf", ver, "1T", 1, a.core, c0_cand, r_4, sizes_5, b_grid)
                c0_key = S.params_str(ver, c0_cand)
                top4 = [r["cand"] for r in res_c[:4]]
                if c0_key not in [S.params_str(ver, x) for x in top4]:
                    top4.append(c0_cand)
                cands_for_d = top4
            else:
                seen = {S.params_str(ver, c): c for c in cands_for_d}
                for r in res_slice:
                    if r["params"] not in seen and len(seen) < 4:
                        seen[r["params"]] = r["cand"]
                cands_for_d = list(seen.values())[:4]

        else:  # v7, v8
            stage_a = self._base_cands(ver)
            for mr, nr in shapes:
                for mc, nc, kc in S.stage_a_blockings(mr, nr):
                    c = dict(default, mr=mr, nr=nr, mc=mc, nc=nc, kc=kc)
                    k = self.make_key(ver, c)
                    if k:
                        stage_a[k] = c
            res_a = self.run_stage("A", ver, "1T", 1, a.core, stage_a, r_4, sizes_7, b_grid)

            kept_shapes: list[tuple[int, int]] = []
            for r in res_a:
                sh = (r["cand"]["mr"], r["cand"]["nr"])
                if sh not in kept_shapes:
                    kept_shapes.append(sh)
                if len(kept_shapes) == 2:
                    break

            shape_winners: dict[str, dict] = {}
            for mr, nr in kept_shapes:
                sh_tag = f"{mr}x{nr}"
                if ver == "v7":
                    kcs = [192, 256, 384, 512, 768, 1024] if nr == 8 else [128, 160, 192, 256, 320, 384]
                    ncs = [384, 768, 1536]
                else:
                    kcs = [96, 128, 160, 192, 256, 384]
                    ncs = [384, 512, 1024]
                mcs5 = distinct_mc_grid(mr, nr, 5)
                mcs6 = distinct_mc_grid(mr, nr, 6)
                a_win = next(r["cand"] for r in res_a if (r["cand"]["mr"], r["cand"]["nr"]) == (mr, nr))

                # Pure Cartesian cube for B_grid_<shape>; a_win enters B_final cleanly.
                bgrid: dict[str, dict] = {}
                for kc in kcs:
                    for mc in mcs5:
                        for nc in ncs:
                            c = dict(a_win, mr=mr, nr=nr, mc=mc, nc=nc, kc=kc)
                            k = self.make_key(ver, c)
                            if k:
                                bgrid[k] = c
                res_bg = self.run_stage(f"B_grid_{sh_tag}", ver, "1T", 1, a.core, bgrid, r_grid, sizes_5, b_grid)
                kc_star = res_bg[0]["cand"]["kc"]

                bslice: dict[str, dict] = {}
                for mc in mcs6:
                    for nc in NC_SLICE_1T:
                        c = dict(res_bg[0]["cand"], mc=mc, nc=nc, kc=kc_star)
                        k = self.make_key(ver, c)
                        if k:
                            bslice[k] = c
                res_bs = self.run_stage(f"B_slice_{sh_tag}", ver, "1T", 1, a.core, bslice, r_grid, sizes_5, b_grid)
                for c in (a_win, res_bg[0]["cand"], res_bs[0]["cand"]):
                    shape_winners[S.params_str(ver, c)] = c

            res_bf = self.run_stage("B_final", ver, "1T", 1, a.core, shape_winners, r_4, sizes_5, b_grid,
                                    required_keys=tuple(shape_winners.keys()))
            c0_cand = res_bf[0]["cand"]
            res_c = self._run_prefetch_stage("C_pf", ver, "1T", 1, a.core, c0_cand, r_4, sizes_5, b_grid)
            c0_key = S.params_str(ver, c0_cand)
            top4 = [r["cand"] for r in res_c[:4]]
            if c0_key not in [S.params_str(ver, x) for x in top4]:
                top4.append(c0_cand)
            cands_for_d = top4

        d_dict = {S.params_str(ver, c): c for c in cands_for_d}
        res_d = self.run_stage("D", ver, "1T", 1, a.core, d_dict, r_d, sizes_5, b_final,
                               required_keys=tuple(d_dict.keys()))
        win = res_d[0]
        section = self._format_section(ver, res_d, sizes_5)
        (self.out / "tuned-section.h").write_text(section, encoding="utf-8")

        if a.lock:
            self._lock_with_rollback(ver, S.VERSIONS[ver][0], section, win["params"], 1, a.core)
        self.cleanup_version_bins(ver)

    def _run_prefetch_stage(self, stage: str, ver: str, topo: str, threads: int, cpus: str,
                            c0: dict, rounds: int, sizes: list[str], bench_args: list[str]) -> list[dict]:
        _, _, lanes, _, switches = S.VERSIONS[ver]
        cands: dict[str, dict] = {}
        k0 = self.make_key(ver, c0)
        cands[k0] = c0
        pf_off = dict(c0, **{p: 0 for p in S.PF})
        k_off = self.make_key(ver, pf_off)
        if k_off:
            cands[k_off] = pf_off
        for pfa in range(5):
            for pfb in range(5):
                c = dict(c0, pfa=pfa, pfb=pfb)
                k = self.make_key(ver, c)
                if k:
                    cands[k] = c
        for p in ("pka", "pkb", "pfc", "fence"):
            if p not in switches:
                continue
            if p == "fence" and c0["nr"] == lanes:
                continue
            for val in S.SWITCH_VALUES[p]:
                c = dict(c0, **{p: val})
                k = self.make_key(ver, c)
                if k:
                    cands[k] = c
        req = tuple(dict.fromkeys(x for x in (k0, k_off) if x and (not self.a.quick or x == k0)))
        return self.run_stage(stage, ver, topo, threads, cpus, cands, rounds, sizes, bench_args, required_keys=req)

    def _format_section(self, ver: str, res_d: list[dict], sizes: list[str]) -> str:
        impl = S.VERSIONS[ver][0]
        mv = ver.upper()
        win = res_d[0]
        s1 = win["median_gflops"]
        lines = [
            f"/* BEGIN {ver}: {impl}; scripts/heatmap_sweep.py {time.strftime('%Y-%m-%d')}, {self.out}",
            f" * `{win['params']}`: {s1:.2f} GFLOPS (geometric mean over N={','.join(sizes)}, "
            f"median of {len(win['rounds'])} processes)",
        ]
        if len(res_d) > 1:
            s2 = res_d[1]["median_gflops"]
            lines.append(f" * runner-up `{res_d[1]['params']}`: {s2:.2f} ({100 * (s2 / s1 - 1):+.2f}%)")
        lines[-1] += " */"
        for p in sorted(win["cand"]):
            m = f"SGEMM_{mv}_{S.MACRO[p]}"
            lines += [f"#ifndef {m}", f"#define {m} {win['cand'][p]}", "#endif"]
        lines.append(f"/* END {ver} */")
        return "\n".join(lines) + "\n"

    def _lock_with_rollback(self, ver: str, impl: str, section: str,
                            expected: str, threads: int, cpus: str) -> None:
        tuned_path = Path("src/sgemm_tuned.h")
        prev_text = tuned_path.read_text(encoding="utf-8")
        try:
            S.write_section(ver, section)
            subprocess.run(
                ["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                 "-DCMAKE_C_FLAGS=", "-DSGEMM_TUNE_SRC=", "-DSGEMM_TUNE_DEFS=",
                 "-DSGEMM_ENABLE_V13_ASM_CTRL=OFF"],
                check=True, stdout=subprocess.DEVNULL,
            )
            subprocess.run(["cmake", "--build", "build", "-j"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(
                ["taskset", "-c", cpus, "build/verify", "--impl", impl, "--threads", str(threads)],
                check=True, stdout=subprocess.DEVNULL, env=clean_child_env(),
            )
            chk = self.out / f"locked-check-{ver}-T{threads}.csv"
            chk.unlink(missing_ok=True)
            subprocess.run(
                ["taskset", "-c", cpus, "build/bench", "--impl", impl,
                 "--sizes", "64", "--threads", str(threads), "--reps", "1", "--warmup", "0",
                 "--pmu", "off", "--csv", str(chk)],
                check=True, stdout=subprocess.DEVNULL, env=clean_child_env(),
            )
            got = {r["params"] for r in csv.DictReader(chk.open(newline="", encoding="utf-8"))}
            if got != {expected}:
                sys.exit(f"build/ reports {got}, expected {expected!r}")
            log(f"locked {ver} (T={threads}) into src/sgemm_tuned.h: `{expected}` (verify + readback passed)")
        except BaseException:
            tmp = tuned_path.with_name("sgemm_tuned.h.tmp")
            tmp.write_text(prev_text, encoding="utf-8")
            os.replace(tmp, tuned_path)
            r = subprocess.run(["cmake", "--build", "build", "-j"], stdout=subprocess.DEVNULL)
            if r.returncode != 0:
                log(f"WARNING: rollback rebuild failed with exit {r.returncode}")
            raise

    # ---- multi-core sweep (v10..v13) -----------------------------------------------------
    def run_mt(self) -> None:
        a = self.a
        versions = a.versions.split(",")
        sizes_mt = ["256", "512"] if a.quick else ["256", "512", "1024", "2048", "3072"]
        assert_disjoint_sizes(sizes_mt, HOLDOUT_MT, "multi-core search sizes")
        assert_disjoint_sizes(sizes_mt, HOLDOUT_1T, "multi-core search sizes vs 1T holdout")

        r_4 = 1 if a.quick else 4
        r_d = 2 if a.quick else 8
        b_grid = ["--blocks", "1", "--warmup", "1" if a.quick else "2",
                  "--reps", "2" if a.quick else "8", "--max-seconds", "30"]
        b_final = ["--blocks", "1", "--warmup", "1" if a.quick else "2",
                   "--reps", "3" if a.quick else "10", "--max-seconds", "30"]

        # Stage M-A: shape x KC screening across v10/v12 at 8T_8p0 and 16T_8p8
        ma_scenarios = [(v, tp) for v in ("v10", "v12") if v in versions for tp in ("8T_8p0", "16T_8p8")]
        if not ma_scenarios:
            ma_scenarios = [(versions[0], "8T_8p0"), (versions[0], "16T_8p8")]

        norm_scores: dict[tuple[int, int, int], list[float]] = defaultdict(list)
        for ver, topo in ma_scenarios:
            threads, cpus = TOPOLOGIES[topo]
            base_def = S.source_defaults(ver, S.VERSIONS[ver][1])
            cands: dict[str, dict] = {}
            for mr, nr in MT_MA_SHAPES:
                mc_lo = S.round_to(2 * mr, mr)
                mc_hi = S.round_to(120, mr)
                for kc in MT_MA_KCS:
                    for mc in dict.fromkeys([mc_lo, mc_hi]):
                        c = dict(base_def, mr=mr, nr=nr, mc=mc, nc=512, kc=kc,
                                 pfa=2, pfb=2, pka=1, pkb=1, pfc=0,
                                 fence=(1 if nr == 32 else 0))
                        k = self.make_key(ver, c)
                        if k:
                            cands[k] = c
            res_ma = self.run_stage(f"MA_{ver}_{topo}", ver, topo, threads, cpus,
                                    cands, r_4, sizes_mt, b_grid)
            best_by_shape_kc: dict[tuple[int, int, int], float] = {}
            for r in res_ma:
                sk = (r["cand"]["mr"], r["cand"]["nr"], r["cand"]["kc"])
                best_by_shape_kc[sk] = max(best_by_shape_kc.get(sk, 0.0), r["median_gflops"])
            peak = max(best_by_shape_kc.values())
            for sk, g in best_by_shape_kc.items():
                norm_scores[sk].append(g / peak)

        complete_sk = {sk: vals for sk, vals in norm_scores.items() if len(vals) == len(ma_scenarios)}
        if not complete_sk:
            sys.exit(f"Stage MA failed: no (MR,NR,KC) completed all {len(ma_scenarios)} scenarios")
        common_sk = max(
            complete_sk,
            key=lambda sk: math.exp(statistics.fmean(math.log(x) for x in complete_sk[sk])),
        )
        mr_star, nr_star, kc_star = common_sk
        log(f"Stage MA winner shape+KC across scenarios: {mr_star}x{nr_star}, KC={kc_star}")
        self.ckpt["meta"]["ma_winner"] = {"mr": mr_star, "nr": nr_star, "kc": kc_star}
        self.save_checkpoint()

        mc_grid = distinct_mc_grid(mr_star, nr_star, 7)
        locked_mt: dict[str, dict[str, dict]] = {}
        active_scenarios = [(v, tp) for (v, tp) in MT_SCENARIOS if v in versions]

        for ver in versions:
            base_def = S.source_defaults(ver, S.VERSIONS[ver][1])
            ver_topos = [tp for (v, tp) in active_scenarios if v == ver]
            locked_mt[ver] = {}
            mb_results: dict[str, list[dict]] = {}

            for topo in ver_topos:
                threads, cpus = TOPOLOGIES[topo]
                cands: dict[str, dict] = {}
                for mc in mc_grid:
                    for nc in NC_MT_GRID:
                        c = dict(base_def, mr=mr_star, nr=nr_star, mc=mc, nc=nc, kc=kc_star,
                                 pfa=2, pfb=2, pka=1, pkb=1, pfc=0,
                                 fence=(1 if nr_star == 32 else 0))
                        k = self.make_key(ver, c)
                        if k:
                            cands[k] = c
                mb_results[topo] = self.run_stage(
                    f"MB_{ver}_{topo}", ver, topo, threads, cpus, cands, r_4, sizes_mt, b_grid
                )

            pf_topo = "16T_8p8" if "16T_8p8" in mb_results else ver_topos[-1]
            pf_threads, pf_cpus = TOPOLOGIES[pf_topo]
            pf_anchor = mb_results[pf_topo][0]["cand"]
            pf_cands: dict[str, dict] = {}
            for pfa, pfb, pka, pkb, pfc in MT_PREFETCH_CANDS:
                c = dict(pf_anchor, pfa=pfa, pfb=pfb, pka=pka, pkb=pkb, pfc=pfc)
                k = self.make_key(ver, c)
                if k:
                    pf_cands[k] = c
            res_mc = self.run_stage(f"MC_pf_{ver}", ver, pf_topo, pf_threads, pf_cpus,
                                    pf_cands, r_4, sizes_mt, b_grid)
            best_pf = res_mc[0]["cand"]

            ver_stage_d: dict[str, list[dict]] = {}
            for topo in ver_topos:
                threads, cpus = TOPOLOGIES[topo]
                finalists: dict[str, dict] = {}
                for r in mb_results[topo][:3]:
                    finalists[r["params"]] = r["cand"]
                pf_variant = dict(
                    mb_results[topo][0]["cand"],
                    pfa=best_pf["pfa"], pfb=best_pf["pfb"],
                    pka=best_pf["pka"], pkb=best_pf["pkb"], pfc=best_pf["pfc"],
                )
                pk = self.make_key(ver, pf_variant)
                if pk:
                    finalists[pk] = pf_variant
                res_md = self.run_stage(
                    f"MD_{ver}_{topo}", ver, topo, threads, cpus, finalists, r_d, sizes_mt, b_final,
                    required_keys=tuple(finalists.keys()),
                )
                ver_stage_d[topo] = res_md
                locked_mt[ver][topo] = {
                    "version": ver,
                    "impl": S.VERSIONS[ver][0],
                    "topology": topo,
                    "threads": threads,
                    "cpus": cpus,
                    "params": res_md[0]["params"],
                    "cand": res_md[0]["cand"],
                    "median_gflops": res_md[0]["median_gflops"],
                    "runner_up": res_md[1]["params"] if len(res_md) > 1 else None,
                    "runner_up_gflops": res_md[1]["median_gflops"] if len(res_md) > 1 else None,
                    "rounds": res_md[0]["rounds"],
                }

            rep_topo = "16T_8p8" if "16T_8p8" in ver_stage_d else ver_topos[-1]
            section = self._format_section(ver, ver_stage_d[rep_topo], sizes_mt)
            (self.out / f"tuned-section-{ver}.h").write_text(section, encoding="utf-8")
            if a.lock:
                rep_t, rep_cpus = TOPOLOGIES[rep_topo]
                self._lock_with_rollback(ver, S.VERSIONS[ver][0], section,
                                         locked_mt[ver][rep_topo]["params"], rep_t, rep_cpus)
            self.cleanup_version_bins(ver)

        mt_json = self.out / "locked_mt.json"
        tmp_json = mt_json.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps({
            "ma_winner": self.ckpt["meta"]["ma_winner"],
            "mc_grid": mc_grid,
            "nc_grid": NC_MT_GRID,
            "sizes": sizes_mt,
            "locked": locked_mt,
        }, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_json, mt_json)
        log(f"wrote multi-core lock table: {mt_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["1t", "mt"], required=True)
    ap.add_argument("--version", choices=["v5", "v6", "v7", "v8", "v9"])
    ap.add_argument("--versions", default="v10,v11,v12,v13")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--core", default="2")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.mode == "1t" and not args.version:
        ap.error("--mode 1t requires --version")

    t0 = time.time()
    eng = SweepEngine(args)
    if args.mode == "1t":
        eng.run_1t(args.version)
    else:
        eng.run_mt()
    log(f"heatmap_sweep ({args.mode}) finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
