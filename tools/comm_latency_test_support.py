"""Shared CPU smoke assertions for the backend and the public replay entrypoint."""

import csv
import hashlib
import json
from pathlib import Path
import re


FIXTURE_DIR = Path(__file__).resolve().parent / "test_assets" / "comm_latency_table"
TABLE_SHA256 = "01559cbe946a0ca2f1fa8c9d1d0320687015a8d54bbd0fdf80ae35cd24fc2746"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_audit(text):
    audit = {}
    for line in text.splitlines():
        if "[comm-latency] " not in line:
            continue
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        key = (fields["layer"], fields["phase"])
        require(key not in audit, f"duplicate audit record {key}")
        audit[key] = fields
    return audit


def parse_report(text):
    parsed = list(csv.reader(text.splitlines()))
    require(len(parsed) >= 4 and parsed[0][0] == "File name", "missing complete CSV summary")
    require(parsed[2][0] == "layer_name", "missing per-layer CSV header")
    report = {}
    for row in parsed[3:]:
        require(len(row) == 17, "incomplete layer CSV row")
        require(row[0] not in report, f"duplicate reported layer {row[0]}")
        report[row[0]] = row
    return parsed, report


def measured_fixture():
    """Load the frozen real table, checking bytes against its archived digest."""
    table = FIXTURE_DIR / "latency.csv"
    provenance = json.loads((FIXTURE_DIR / "provenance.json").read_text())
    require(sha256(table) == TABLE_SHA256 == provenance["table_sha256"],
            "frozen measured table hash differs from its source")
    require(provenance["synthetic_values"] is False, "fixture must contain real measurements")
    with table.open(newline="") as source:
        rows = list(csv.DictReader(source))
    require(len(rows) == provenance["measured_key_count"] == 14, "expected 14 measured keys")
    keys = {(r["group"], int(r["nranks"]), r["op"], int(r["bytes"])) for r in rows}
    require(len(keys) == len(rows), "duplicate measured fixture key")
    return rows


def assert_measured_smoke(audit_text: str, report_csv: Path) -> dict:
    """Require every real key's exact ns/source and its rounded reported cost.

    The caller must also assert process success; this checks the completed output
    of tools/test_assets/comm_latency_table/workload.txt, with default overlap.
    """
    rows = measured_fixture()
    require("SimAI-Analytical finished." in audit_text, "missing successful completion")
    require(audit_text.count("[comm-latency-mode] source=measured-table") == 1,
            "missing unique measured-table startup record")
    audit = parse_audit(audit_text)
    parsed, report = parse_report(Path(report_csv).read_text())
    expected = {}
    for row in rows:
        name = f"measured_{row['op']}_{row['bytes']}"
        expected[name] = [("fwd", row["group"], int(row["nranks"]), row["op"],
                           int(row["bytes"]), int(row["latency_ns"]), "measured-table")]
        expected[name] += [("ig", "NONE", 4, "NONE", 0, 0, "none"),
                           ("wg", "NONE", 1, "NONE", 0, 0, "none")]
    expected["smallcontrol"] = [
        ("fwd", "TP", 4, "ALLREDUCE", 4096, 12000, "native-small"),
        ("ig", "TP", 4, "ALLGATHER", 4, 12000, "native-small"),
        ("wg", "NONE", 1, "NONE", 0, 0, "none"),
    ]
    require(set(report) == set(expected), "incomplete measured workload report")
    require(set(audit) == {(name, phase[0]) for name, phases in expected.items()
                           for phase in phases}, "incomplete measured workload audit")
    total_ns = 0
    for name, phases in expected.items():
        require([int(report[name][i]) for i in (2, 3, 4)] == [1, 3, 2],
                f"{name}: computation costs changed")
        for phase, group, nranks, op, size, latency, source in phases:
            record = audit[name, phase]
            actual_key = (record["group"], int(record["nranks"]), record["op"], int(record["bytes"]))
            require(actual_key == (group, nranks, op, size), f"{name}/{phase}: incorrect effective key")
            require(record["source"] == source, f"{name}/{phase}: incorrect latency source")
            require(int(record["latency_ns"]) == latency, f"{name}/{phase}: latency is not exact ns")
            total_column, exposed_column = {"fwd": (8, 5), "wg": (11, 6), "ig": (14, 7)}[phase]
            for column in (total_column, exposed_column):
                require(int(report[name][column]) == round(latency / 1000),
                        f"{name}/{phase}: reported cost does not use selected latency")
            total_ns += latency
    summary = {name.strip(): value.strip() for name, value in zip(parsed[0], parsed[1])}
    exposed_us = round(total_ns / 1000)
    compute_us = len(expected) * 6
    for column in ("Expose TP comm", "total exposed comm"):
        require(int(summary[column].split()[0]) == exposed_us, f"incorrect summary {column}")
    require(int(summary["total comp"].split()[0]) == compute_us, "incorrect summary computation")
    require(int(summary["Total time"]) == round(compute_us + total_ns / 1000),
            "summary total does not include exact measured communication")
    return {"measured_keys": len(rows), "smallcontrol_ns": 12000,
            "table_sha256": TABLE_SHA256, "total_communication_ns": total_ns,
            "audit_records": len(audit)}
