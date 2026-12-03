#!/usr/bin/env python3
"""Run all 14 frozen real measured keys plus native-small controls on the CPU.

Requires an already-built Analytical binary. No GPU measurement or build occurs.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from comm_latency_test_support import (
    FIXTURE_DIR,
    assert_measured_smoke,
    measured_fixture,
    require,
    sha256,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--ratio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new, nonexistent directory")
    parser.add_argument("--timeout", type=float, default=10, help="seconds for the tiny simulation")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    ratios = args.ratio_dir.resolve(strict=True)
    measured_fixture()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "results").mkdir()
    for name in ("latency.csv", "provenance.json", "workload.txt"):
        shutil.copyfile(FIXTURE_DIR / name, output / name)
    ratio_parent = output / "astra-sim-alibabacloud" / "inputs"
    ratio_parent.mkdir(parents=True)
    (ratio_parent / "ratio").symlink_to(ratios, target_is_directory=True)
    workload = output / "workload.txt"
    table = output / "latency.csv"
    command = [str(binary), "-w", str(workload), "-g", "4", "-g_p_s", "4",
               "-nv", "50.16639223735704", "-nic", "50", "-n_p_s", "1",
               "-r", "measured-", "--comm-latency-table", str(table)]
    env = dict(os.environ, AS_LOG_NAME=str(output / "simccl.log"), LC_ALL="C.UTF-8")
    manifest = {
        "argv": command,
        "cwd": str(output),
        "environment": {name: env[name] for name in ("AS_LOG_NAME", "LC_ALL")},
        "binary": {"path": str(binary), "sha256": sha256(binary)},
        "workload_sha256": sha256(workload),
        "table_sha256": sha256(table),
        "provenance_sha256": sha256(output / "provenance.json"),
        "ratios": {p.name: sha256(p) for p in sorted(ratios.glob("*.csv"))},
    }
    (output / "command.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {"synthetic_values": False, "status": "fail"}
    try:
        with (output / "sim.log").open("w") as log:
            completed = subprocess.run(command, cwd=output, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
        summary["returncode"] = completed.returncode
        require(completed.returncode == 0, f"simulation exited {completed.returncode}; see sim.log")
        summary.update(assert_measured_smoke((output / "sim.log").read_text(),
                                            output / "results" / "measured-EndToEnd.csv"))
        summary["status"] = "pass"
    except Exception as error:
        summary["error"] = str(error)
        raise
    finally:
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"PASS: all 14 real measured keys and native-small controls; {output / 'summary.json'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
