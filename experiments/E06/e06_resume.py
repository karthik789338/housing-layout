import subprocess
import sys
from pathlib import Path
from datetime import datetime
import e06_holdout_pilot_fixed as h

out = h.OUT
m = h.verify_frozen(out)

d = out / "replay"
seed = m["seed"]
n = m["replicates"]
expected = m["candidates"] * 7

routes = d / "routes"
vis = d / "visibility"
mech = d / "mechanisms"
rec = d / "recovery"
impact = d / "impact"

# Verify completed stages before reusing them.
for folder in [routes, vis, mech]:
    s = h.unc.read(folder / "summary.json")
    assert s["requested_pairs"] == expected
    assert s["seed"] == seed

    if folder == routes:
        assert sum(s["status"].values()) == expected
        assert s["simulated_journeys"] == expected * n
        assert s["environment_mode"] == (
            "EXACT_DEVELOPMENT_ROUTE_AND_ILLUMINATION_REUSE"
        )
    else:
        assert s["status"] == {"PASS": expected}
        assert s["journeys"] == expected * n
        assert s.get("failed_controls", 0) == 0

    print("REUSING COMPLETED:", folder, flush=True)

def run_stage(script, args, folder):
    summary = folder / "summary.json"

    if not summary.exists():
        # Preserve any interrupted results.
        if folder.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder.rename(
                folder.with_name(folder.name + "_partial_" + stamp)
            )

        cmd = [sys.executable, "-u", script]
        cmd += list(map(str, args))

        print("RUN:", script, flush=True)
        subprocess.run(cmd, check=True)

    s = h.unc.read(summary)

    assert s["requested_pairs"] == expected
    assert s["status"] == {"PASS": expected}
    assert s["seed"] == seed
    assert s["journeys"] == expected * n
    assert s.get("failed_controls", 0) == 0

    print("VERIFIED:", folder, flush=True)

run_stage(
    "experiments/E04/e04_recovery_pilot.py",
    ["--input", mech,
     "--route-input", routes,
     "--output", rec,
     "--seed", seed],
    rec
)

run_stage(
    "experiments/E04/e04_impact_pilot.py",
    ["--input", rec,
     "--route-input", routes,
     "--output", impact],
    impact
)

checks = h.verify_environment(out)
print("ENVIRONMENT CHECKS:", checks, flush=True)

h.opt.write(
    d / "summary.json",
    dict(
        pairs=expected,
        journeys=expected * n,
        replicates=n,
        seed=seed,
        environment_mode=(
            "EXACT_DEVELOPMENT_ROUTE_AND_ILLUMINATION_REUSE"
        )
    )
)

print("REPLAY COMPLETED", flush=True)

h.analyze(out)

print("HOLDOUT ANALYSIS COMPLETED", flush=True)
