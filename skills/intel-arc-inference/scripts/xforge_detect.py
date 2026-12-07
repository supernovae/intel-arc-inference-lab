#!/usr/bin/env python3
"""Detect IntelLabs/X-Forge and supporting Intel Arc profiling/compiler tools."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


TOOL_GROUPS = {
    "x_forge": ("x-forge", "x-forge-skill", "x-forge-mcp"),
    "profilers": ("unitrace", "vtune"),
    "compilers": ("ocloc", "clang", "llvm-spirv", "icpx"),
    "agent_clis": ("claude", "codex", "copilot"),
}


def find_tools(search_path):
    found = {}
    for group, names in TOOL_GROUPS.items():
        found[group] = {name: shutil.which(name, path=search_path) for name in names}
    return found


def probe_unitrace_metrics(unitrace_bin, timeout_s=5.0):
    try:
        proc = subprocess.run(
            [unitrace_bin, "--metric-list"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"probed": False, "error": str(exc), "compute_basic": None, "eu_stall": None}
    combined = f"{proc.stdout}\n{proc.stderr}"
    return {
        "probed": True,
        "returncode": proc.returncode,
        "compute_basic": "ComputeBasic" in combined,
        "eu_stall": "EuStallSampling" in combined,
    }


def find_calibrations(cache_dir):
    cal_dir = cache_dir / "calibration"
    if not cal_dir.is_dir():
        return []
    return sorted(str(p) for p in cal_dir.glob("*.json"))


def detect(search_path=None, cache_dir=None, probe=True):
    tools = find_tools(search_path)
    xf = tools["x_forge"]
    prof = tools["profilers"]
    comp = tools["compilers"]
    agents = tools["agent_clis"]

    unitrace_metrics = None
    if prof["unitrace"] and probe:
        unitrace_metrics = probe_unitrace_metrics(prof["unitrace"])

    cal_root = cache_dir
    if cal_root is None:
        cal_root = Path(os.environ.get("X_FORGE_CACHE", Path.home() / ".cache" / "x_forge"))
    calibrations = find_calibrations(cal_root)

    has_xf = bool(xf["x-forge"])
    has_skill = bool(xf["x-forge-skill"])
    has_mcp = bool(xf["x-forge-mcp"])
    has_agent = any(agents.values())
    has_unitrace = bool(prof["unitrace"])
    has_vtune = bool(prof["vtune"])

    capabilities = {
        "installed": has_xf or has_skill,
        "kernel_opt": has_xf,
        "skill_tools": has_skill,
        "mcp_server": has_mcp,
        "model_run": has_xf and has_unitrace and has_agent,
        "opencl_builtin": has_xf and bool(comp["clang"]) and bool(comp["llvm-spirv"]),
        "external_host_bridge": has_xf and bool(comp["ocloc"]),
        "sycl_opt": has_xf and bool(comp["icpx"]),
        "unitrace_available": has_unitrace,
        "vtune_available": has_vtune,
        "unitrace_compute_basic": unitrace_metrics["compute_basic"] if unitrace_metrics else None,
        "unitrace_eu_stall": unitrace_metrics["eu_stall"] if unitrace_metrics else None,
    }

    recommended = []
    if not capabilities["installed"]:
        recommended.append("manual_arc_skill_loop")
    else:
        if capabilities["external_host_bridge"]:
            recommended.append("xforge_external_host_bridge")
        if capabilities["model_run"]:
            recommended.append("xforge_model_run")
        if capabilities["opencl_builtin"]:
            recommended.append("xforge_opencl_builtin")
        if capabilities["sycl_opt"]:
            recommended.append("xforge_sycl_opt")
        if capabilities["mcp_server"]:
            recommended.append("xforge_mcp")
        if not recommended:
            recommended.append("xforge_kernel_dspy")

    notes = []
    if not capabilities["installed"]:
        notes.append("X-Forge not found on PATH; use the standard Arc skill profiling and ABBA workflow, or install IntelLabs/X-Forge.")
    else:
        if not has_unitrace:
            notes.append("unitrace not found on PATH; x-forge run and hardware-counter profiling require Intel PTI unitrace.")
        elif unitrace_metrics and unitrace_metrics.get("eu_stall") and not unitrace_metrics.get("compute_basic"):
            notes.append("unitrace lists EuStallSampling without ComputeBasic; install intel/metrics-library (libigdml) and add it to LD_LIBRARY_PATH.")
        if not has_agent:
            notes.append("No workspace agent CLI (claude, codex, copilot) on PATH; use --engine dspy/dspy-agent or install an agent CLI for x-forge run.")
        if has_xf and comp["ocloc"] and not (comp["clang"] and comp["llvm-spirv"]):
            notes.append("ocloc is present without clang/llvm-spirv; prefer --external-benchmark/--external-validate for native OpenCL C engines like TensorFold.")
        if not calibrations:
            notes.append("No calibration JSON found in cache; run 'x-forge calibrate' on the target GPU before x-forge run.")

    return {
        "installed": capabilities["installed"],
        "tools": tools,
        "unitrace_metrics": unitrace_metrics,
        "calibrations": calibrations,
        "capabilities": capabilities,
        "recommended_modes": recommended,
        "notes": notes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-path", default=None, help="Override PATH when searching for tools")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override X_FORGE_CACHE directory")
    parser.add_argument("--no-probe", action="store_true", help="Skip running unitrace --metric-list")
    args = parser.parse_args()
    result = detect(search_path=args.search_path, cache_dir=args.cache_dir, probe=not args.no_probe)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
