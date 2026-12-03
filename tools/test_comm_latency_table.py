#!/usr/bin/env python3
"""CPU-only synthetic latency-table regressions against a frozen formula binary.

Never builds, invokes GPUs, or uses synthetic values in production workloads.
Each tiny invocation archives its command, workload, log and complete CSV.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from comm_latency_test_support import parse_audit, parse_report, require, sha256


HEADER = "group,nranks,op,bytes,latency_ns\n"
MIB = 1048576
LARGE = {
    ("TP", 4, "ALLREDUCE", MIB): 2345678,
    ("TP", 4, "ALLGATHER", MIB): 3456789,
    ("TP", 4, "ALLREDUCE", 2 * MIB): 4567891,
    ("TP", 4, "ALLGATHER", 2 * MIB): 5678912,
    ("DP", 4, "ALLREDUCE", MIB): 6789123,
    ("DP", 4, "ALLGATHER", MIB): 7891234,
    ("DP", 4, "REDUCESCATTER", 2 * MIB): 8912345,
}
# name, forward op/bytes, input-gradient op/bytes, weight-gradient op/bytes.
ROWS = [
    ("small2", "ALLREDUCE", 2, "ALLGATHER", 2, "NONE", 0),
    ("small2_swapped", "ALLGATHER", 2, "ALLREDUCE", 2, "NONE", 0),
    ("small4", "ALLREDUCE", 4, "ALLGATHER", 4, "NONE", 0),
    ("small4_swapped", "ALLGATHER", 4, "ALLREDUCE", 4, "NONE", 0),
    ("small4096", "ALLREDUCE", 4096, "ALLGATHER", 4096, "NONE", 0),
    ("below1m", "ALLREDUCE", MIB - 1, "ALLGATHER", MIB - 1, "NONE", 0),
    ("at1m", "ALLREDUCE", MIB, "ALLGATHER", MIB, "NONE", 0),
    ("at2m", "ALLREDUCE", 2 * MIB, "ALLGATHER", 2 * MIB, "NONE", 0),
    ("repeat1m", "ALLREDUCE", MIB, "ALLGATHER", MIB, "NONE", 0),
    ("repeat_swapped", "ALLGATHER", MIB, "ALLREDUCE", MIB, "NONE", 0),
    ("none_large", "NONE", 3 * MIB, "NONE", 3 * MIB, "NONE", 3 * MIB),
]
WG_ROWS = [
    ("wg_small", "NONE", 0, "NONE", 0, "ALLREDUCE", 4),
    ("wg_below1m", "NONE", 0, "NONE", 0, "ALLGATHER", MIB - 1),
    ("wg_at1m", "ALLREDUCE", MIB, "ALLREDUCE", MIB, "ALLREDUCE", MIB),
    ("wg_gather", "ALLGATHER", MIB, "ALLGATHER", MIB, "ALLGATHER", MIB),
    ("wg_scatter", "NONE", 0, "NONE", 0, "REDUCESCATTER", 2 * MIB),
]
# IG and WG remain truly 0/1B; FWD=1 is deliberately expected to become 4096B.
ZERO_ONE_ROWS = [
    (f"{op.lower()}_{size}b", op, size, op, size, op, size)
    for op in ("ALLREDUCE", "ALLGATHER") for size in (0, 1)
]


def workload_text(rows, gpus=4):
    header = ("HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 4 "
              f"ep: 1 pp: 1 vpp: 1 ga: 1 all_gpus: {gpus} checkpoints: 0 checkpoint_initiates: 0\n")
    return header + str(len(rows)) + "\n" + "".join(
        f"{name} -1 1000 {fop} {fbytes} 2000 {iop} {ibytes} 3000 {wop} {wbytes} 0\n"
        for name, fop, fbytes, iop, ibytes, wop, wbytes in rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline-binary", type=Path, required=True)
    parser.add_argument("--ratio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new, nonexistent directory")
    parser.add_argument("--timeout", type=float, default=10, help="seconds per tiny invocation")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    baseline = args.baseline_binary.resolve(strict=True)
    ratios = args.ratio_dir.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixtures = output / "synthetic-table-only"
    fixtures.mkdir()
    valid = fixtures / "latencies.csv"
    valid_text = HEADER + "".join(
        f"{group},{ranks},{op},{size},{latency}\n"
        for (group, ranks, op, size), latency in LARGE.items()
    )
    valid.write_text(valid_text)
    small_entries = fixtures / "small-entries-must-be-ignored.csv"
    small_entries.write_text(valid_text + "".join(
        f"{group},4,{op},{size},9999999\n"
        for group in ("TP", "DP") for op in ("ALLREDUCE", "ALLGATHER")
        for size in (1, 2, 4, 4096, MIB - 1)
    ))
    manifest = {
        "synthetic": True,
        "purpose": "FUNCTIONAL TESTS ONLY; not measured and forbidden for production replay",
        "candidate": {"path": str(binary), "sha256": sha256(binary)},
        "baseline": {"path": str(baseline), "sha256": sha256(baseline)},
        "ratios": {p.name: sha256(p) for p in sorted(ratios.glob("*.csv"))},
    }
    (fixtures / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = []

    def run(name, rows=ROWS, table=None, executable=binary, nv="50.16639223735704",
            nic="50", gpus=4, extra=()):
        directory = output / name
        directory.mkdir()
        (directory / "results").mkdir()
        ratio_parent = directory / "astra-sim-alibabacloud" / "inputs"
        ratio_parent.mkdir(parents=True)
        (ratio_parent / "ratio").symlink_to(ratios, target_is_directory=True)
        workload = directory / "workload.txt"
        workload.write_text(workload_text(rows, gpus))
        command = [str(executable), "-w", str(workload), "-g", str(gpus), "-g_p_s", "4",
                   "-nv", nv, "-nic", nic, "-n_p_s", "1", "-r", "case-"]
        if table is not None:
            command.extend(["--comm-latency-table", str(table)])
        command.extend(extra)
        env = dict(os.environ, AS_LOG_NAME=str(directory / "simccl.log"), LC_ALL="C.UTF-8")
        (directory / "command.json").write_text(json.dumps({
            "argv": command, "cwd": str(directory), "AS_LOG_NAME": env["AS_LOG_NAME"],
            "LC_ALL": env["LC_ALL"], "workload_sha256": sha256(workload),
            "table_sha256": sha256(table) if table is not None and table.is_file() else None,
        }, indent=2) + "\n")
        with (directory / "sim.log").open("w") as log:
            completed = subprocess.run(command, cwd=directory, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
        text = (directory / "sim.log").read_text()
        csv_path = directory / "results" / "case-EndToEnd.csv"
        csv_text = csv_path.read_text() if csv_path.exists() else ""
        results.append({"name": name, "returncode": completed.returncode,
                        "log": str(directory / "sim.log")})
        return completed.returncode, text, csv_text

    def succeeded(name, **kwargs):
        code, text, csv_text = run(name, **kwargs)
        require(code == 0, f"{name}: exit {code}; see sim.log")
        require("SimAI-Analytical finished." in text, f"{name}: missing completion")
        parse_report(csv_text)
        return text, csv_text

    def rejected(name, reason, **kwargs):
        code, text, csv_text = run(name, **kwargs)
        require(code != 0, f"{name}: invalid input incorrectly succeeded")
        require(reason in text, f"{name}: missing diagnostic {reason!r}; see sim.log")
        require("SimAI-Analytical finished." not in text, f"{name}: printed false success")
        require(not csv_text.startswith("File name,"), f"{name}: published complete result on failure")
        return text

    def check_table_run(name, rows=ROWS, gpus=4, **kwargs):
        text, csv_text = succeeded(name, rows=rows, gpus=gpus, **kwargs)
        require(text.count("[comm-latency-mode] source=measured-table") == 1,
                f"{name}: missing unique startup source record")
        audit = parse_audit(text)
        _, report = parse_report(csv_text)
        require(set(report) == {row[0] for row in rows}, f"{name}: incomplete layer report")
        require(set(audit) == {(row[0], phase) for row in rows for phase in ("fwd", "ig", "wg")},
                f"{name}: incomplete source audit")
        for layer, fop, fbytes, iop, ibytes, wop, wbytes in rows:
            for phase, op, size, column in (("fwd", fop, fbytes, 8),
                                            ("ig", iop, ibytes, 14), ("wg", wop, wbytes, 11)):
                record = audit[layer, phase]
                effective = 4096 if phase == "fwd" and 0 < size < 4096 else size
                group, ranks = ("DP", gpus // 4) if phase == "wg" else ("TP", 4)
                source = ("none" if op == "NONE" else "native-small" if 1 < effective < MIB
                          else "measured-table" if effective >= MIB else "formula")
                latency = (0 if op == "NONE" else 12000 if 1 < effective < MIB else
                           LARGE[group, ranks, op, effective])
                require(record["source"] == source, f"{name}/{layer}/{phase}: wrong source")
                require(record["op"] == op and int(record["bytes"]) == effective,
                        f"{name}/{layer}/{phase}: wrong effective size (requested {size}B)")
                require(int(record["latency_ns"]) == latency,
                        f"{name}/{layer}/{phase}: expected exactly {latency} ns")
                if op != "NONE":
                    require(record["group"] == group and int(record["nranks"]) == ranks,
                            f"{name}/{layer}/{phase}: wrong communicator")
                require(int(report[layer][column]) == round(latency / 1000),
                        f"{name}/{layer}/{phase}: report does not use selected latency")
        return csv_text

    def compare_formula(name, rows=ROWS, **kwargs):
        _, old_csv = succeeded(name + "-baseline", executable=baseline, rows=rows, **kwargs)
        text, new_csv = succeeded(name + "-candidate", rows=rows, **kwargs)
        require("[comm-latency-mode] source=formula" in text, "formula source not recorded")
        require(new_csv == old_csv, f"{name}: no-table CSV differs from frozen formula binary")
        return old_csv

    try:
        measured_csv = check_table_run("table-boundaries", table=valid)
        require(measured_csv == check_table_run("small-rows-ignored", table=small_entries),
                "small table entries altered native TP timing")
        require(measured_csv == check_table_run("table-bandwidth-independent", table=valid, nv="121.8634"),
                "table mode was incorrectly scaled by bus bandwidth")
        wg_csv = check_table_run("weight-gradient", rows=WG_ROWS, gpus=16, table=valid)
        require(wg_csv == check_table_run("wg-small-rows-ignored", rows=WG_ROWS, gpus=16, table=small_entries),
                "small table entries altered native WG timing")
        require(wg_csv == check_table_run("wg-bandwidth-independent", rows=WG_ROWS, gpus=16,
                                         table=valid, nv="121.8634", nic="100"),
                "WG table latency was incorrectly scaled by bandwidth")
        compare_formula("formula-frozen")
        compare_formula("formula-fast", nv="121.8634")
        compare_formula("formula-weight-gradient", rows=WG_ROWS, gpus=16)

        # Low NVLink bandwidth makes the true TP input-gradient 1B cost observable.
        # DP weight-gradient retains the legacy formula, whose tiny-message
        # result need not be positive; compare its complete CSV to the baseline.
        for label, nv, nic in (("normal", "50.16639223735704", "50"),
                               ("slow", "0.0001", "0.0001")):
            old_csv = compare_formula("zero-one-" + label, rows=ZERO_ONE_ROWS, gpus=16, nv=nv, nic=nic)
            text, table_csv = succeeded("zero-one-table-" + label, rows=ZERO_ONE_ROWS, gpus=16,
                                        nv=nv, nic=nic, table=small_entries)
            require(table_csv == old_csv, f"{label}: table changed the native 0/1B path")
            audit = parse_audit(text)
            require(len(audit) == len(ZERO_ONE_ROWS) * 3, "missing zero/one-byte audits")
            for layer, fop, size, iop, _, wop, _ in ZERO_ONE_ROWS:
                for phase, op in (("fwd", fop), ("ig", iop), ("wg", wop)):
                    record = audit[layer, phase]
                    clamped = phase == "fwd" and size == 1
                    require(record["op"] == op and int(record["bytes"]) == (4096 if clamped else size),
                            f"{layer}/{phase}: not the true 0/1B or native-clamped path")
                    require(record["source"] == ("native-small" if clamped else "formula"),
                            f"{layer}/{phase}: wrong tiny-message source")
                    require(record["group"] == ("DP" if phase == "wg" else "TP") and record["nranks"] == "4",
                            f"{layer}/{phase}: wrong tiny communicator")
                    latency = int(record["latency_ns"])
                    if clamped:
                        require(latency == 12000, "forward 1B must retain native 4096B timing")
                    elif size == 0:
                        require(latency == 0, "zero-byte formula must remain zero")
                    elif label == "slow" and phase == "ig":
                        require(latency > 0 and latency != 9999999,
                                "true TP input-gradient 1B formula must be observable and ignore the table")

        late_miss = [("valid_first", "ALLREDUCE", MIB, "NONE", 0, "NONE", 0),
                     ("late_missing", "ALLREDUCE", MIB + 1, "NONE", 0, "NONE", 0)]
        late_text = rejected("late-missing-size", f"missing key group=TP,nranks=4,op=ALLREDUCE,bytes={MIB + 1}",
                             rows=late_miss, table=valid)
        require(("valid_first", "fwd") in parse_audit(late_text), "late failure did not follow a completed layer")
        rejected("missing-wg-key", f"missing key group=DP,nranks=4,op=ALLREDUCE,bytes={MIB + 1}",
                 rows=[("wg_missing", "NONE", 0, "NONE", 0, "ALLREDUCE", MIB + 1)], gpus=16, table=valid)
        for field, replacement in (("group", "DP"), ("nranks", "2"), ("op", "ALLGATHER")):
            fields = ["TP", "4", "ALLREDUCE", str(MIB), "123"]
            fields[{"group": 0, "nranks": 1, "op": 2}[field]] = replacement
            path = fixtures / f"wrong-{field}.csv"
            path.write_text(HEADER + ",".join(fields) + "\n")
            rejected(f"missing-{field}", "missing key group=TP,nranks=4,op=ALLREDUCE", table=path,
                     rows=[("exact_key_required", "ALLREDUCE", MIB, "NONE", 0, "NONE", 0)])

        invalid = {
            "empty": ("", "missing CSV header"),
            "no-rows": (HEADER, "no data rows"),
            "header": ("group,nranks,op,bytes,latency\n", "expected exact header"),
            "duplicate": (valid_text + f"TP,4,ALLREDUCE,{MIB},999\n", "duplicate key"),
            "canonical-duplicate": (valid_text + f"TP,04,ALLREDUCE,0{MIB},999\n", "duplicate key"),
            "blank-row": (valid_text + "\n", "exactly 5"),
            "few-fields": (HEADER + f"TP,4,ALLREDUCE,{MIB}\n", "exactly 5"),
            "extra-fields": (HEADER + f"TP,4,ALLREDUCE,{MIB},123,extra\n", "exactly 5"),
            "bad-group": (HEADER + f"tp,4,ALLREDUCE,{MIB},123\n", "invalid group"),
            "bad-op": (HEADER + f"TP,4,allreduce,{MIB},123\n", "invalid op"),
        }
        for field, index in (("nranks", 1), ("bytes", 3), ("latency_ns", 4)):
            for label, value in (("zero", "0"), ("negative", "-1"), ("fraction", "1.5"),
                                 ("overflow", "18446744073709551616"), ("empty", ""),
                                 ("nonfinite", "nan"), ("whitespace", " 1")):
                row = ["TP", "4", "ALLREDUCE", str(MIB), "123"]
                row[index] = value
                invalid[f"{field}-{label}"] = (HEADER + ",".join(row) + "\n", f"invalid {field}")
        invalid["rank-int-overflow"] = (HEADER + f"TP,2147483648,ALLREDUCE,{MIB},123\n", "invalid nranks")
        for name, (contents, reason) in invalid.items():
            path = fixtures / f"invalid-{name}.csv"
            path.write_text(contents)
            rejected(f"reject-{name}", reason, table=path)
        rejected("unreadable-table", "cannot open", table=fixtures / "does-not-exist.csv")
        rejected("missing-option-value", "requires one CSV path", extra=["--comm-latency-table"])
        rejected("empty-option-value", "requires one CSV path", extra=["--comm-latency-table", ""])
        rejected("repeated-option", "may be specified only once", table=valid,
                 extra=["--comm-latency-table", str(valid)])
        _, help_text, _ = run("help", extra=["--help"])
        require("--comm-latency-table CSV" in help_text, "missing CLI help")
        (output / "summary.json").write_text(json.dumps({
            "status": "pass", "synthetic": True, "runs": results,
        }, indent=2) + "\n")
        print(f"PASS: {len(results)} isolated CPU invocations; results: {output / 'summary.json'}")
    except Exception as error:
        (output / "summary.json").write_text(json.dumps({
            "status": "fail", "synthetic": True, "error": str(error), "runs": results,
        }, indent=2) + "\n")
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
