#!/usr/bin/env python3
"""Generate clice compilation databases on local disk without building SimAI."""

import json
import os
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DB = Path.home() / ".cache/clice" / ROOT.relative_to(ROOT.anchor) / "commands"
ASTRA = ROOT / "astra-sim-alibabacloud"
SIMCCL = ROOT / "SimCCL/src"


def configure(source, build, *options):
    subprocess.run(["cmake", "-S", source, "-B", build,
                    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", *options], check=True)


def link_tree(source, dest, exclude=()):
    dest.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.name.startswith(".") or entry.name in exclude:
            continue
        target = dest / entry.name
        if not target.is_symlink():
            target.symlink_to(entry)


def configure_ns3(mock):
    # ns-3 writes a lock file into its source root, and the SimAI build stages
    # ASTRA and SimCCL under applications/. Mirror only those directory levels;
    # all sources stay live symlinks to the checkout, not stale local copies.
    source = ROOT / "ns-3-alibabacloud/simulation"
    tree = DB / "ns3-source"
    apps = tree / "src/applications"
    scratch = tree / "scratch"
    link_tree(source, tree, {"src", "scratch", "build", "cmake-cache"})
    link_tree(source / "src", tree / "src", {"applications"})
    link_tree(source / "src/applications", apps, {"astra-sim", "SimCCL"})
    link_tree(source / "scratch", scratch)
    link_tree(ASTRA / "astra-sim/network_frontend/ns3", scratch)
    (apps / "SimCCL").mkdir(exist_ok=True)
    for alias, target in [(apps / "astra-sim", ASTRA / "astra-sim"),
                          (apps / "SimCCL/mock", SIMCCL / "mock" / mock)]:
        if alias.is_symlink():
            alias.unlink()
        alias.symlink_to(target)

    build = DB / "ns3-cmake"
    configure(tree, build, "-DNS3_MTP=ON", "-DNS3_PRECOMPILE_HEADERS=OFF",
              f"-DNS3_OUTPUT_DIRECTORY={DB / 'ns3-output'}")

    # Key each command by the actual editor path, retaining generated header
    # paths and the staged include layout that ns-3 compiled against.
    entries = json.loads((build / "compile_commands.json").read_text())
    for entry in entries:
        staged = entry["file"]
        actual = str(Path(staged).resolve())
        entry["file"] = actual
        entry["arguments"] = [actual if arg == staged else arg
                              for arg in shlex.split(entry.pop("command"))]
    output = DB / "ns3/compile_commands.json"
    output.parent.mkdir(exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(entries))
    temp.replace(output)


if __name__ == "__main__":
    version = os.environ.get("SIMAI_NCCL_VERSION", "v2.30")
    configure(ASTRA / "build/simai_analytical", DB / "analytical", "-DUSE_ANALYTICAL=ON")
    configure(SIMCCL, DB / "simccl", f"-DMOCK_VERSION={version}")
    configure_ns3(version)
