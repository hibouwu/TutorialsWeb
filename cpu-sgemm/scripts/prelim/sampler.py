"""Per-second sampler for the frequency stability test: scaling_cur_freq of every CPU and the
k10temp temperatures Tctl/Tccd1/Tccd2 (hwmon found by name: its number can change at boot)."""
import glob, os, sys, time
out = open(sys.argv[1], "w")
h = next(os.path.dirname(p) for p in glob.glob("/sys/class/hwmon/hwmon*/name")
         if open(p).read().strip() == "k10temp")
ncpu = len(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq"))
print("t_s," + ",".join(f"cpu{c}" for c in range(ncpu)) + ",tctl,tccd1,tccd2", file=out, flush=True)
t0 = time.monotonic()
while True:
    f = [open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read().strip() for c in range(ncpu)]
    t = [str(int(open(f"{h}/temp{i}_input").read()) / 1000) for i in (1, 3, 4)]
    print(f"{time.monotonic() - t0:.2f}," + ",".join(f + t), file=out, flush=True)
    time.sleep(1.0)
