"""Print the common N:K table of a calibration run's meta.json (exits if labels differ)."""
import json, sys
ks = {}
for e in json.load(open(sys.argv[1]))["batch"]:
    if ks.setdefault(e["N"], e["K"]) != e["K"]:
        sys.exit("N=%d: labels calibrated different K" % e["N"])
print(",".join(f"{n}:{k}" for n, k in sorted(ks.items())))
