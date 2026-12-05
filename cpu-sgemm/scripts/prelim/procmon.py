"""Per-second per-process CPU sampler (non-bench processes > 3% in a second, with last CPU)."""
import os, sys, time
out = open(sys.argv[1], "w"); tick = os.sysconf("SC_CLK_TCK"); me = os.getpid()
def snap():
    d = {}
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == me: continue
        try:
            s = open(f"/proc/{p}/stat").read(); r = s.rfind(")"); f = s[r + 2:].split()
            d[int(p)] = (s[s.find("(") + 1:r], int(f[11]) + int(f[12]), int(f[36]))
        except Exception: pass
    return d
t0 = time.monotonic(); a = snap()
while True:
    time.sleep(1.0); b = snap(); t = time.monotonic() - t0
    for p, (n, c, cpu) in b.items():
        if p in a and n != "bench":
            pct = 100 * (c - a[p][1]) / tick
            if pct > 3: print(f"{t:.1f},{p},{n},{cpu},{pct:.0f}", file=out, flush=True)
    a = b
