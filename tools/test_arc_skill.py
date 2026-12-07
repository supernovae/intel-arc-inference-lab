"""Exercise the portable Arc helpers without requiring a GPU in CI."""
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1] / "skills" / "intel-arc-inference"
SCRIPTS = SKILL / "scripts"


def run(script, *args):
    return subprocess.run([sys.executable, SCRIPTS / script, *args], capture_output=True, text=True)


class ArcHelpers(unittest.TestCase):
    def test_inventory_distinguishes_igpu_dgpu_and_unknowns(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for n, (vendor, kind, pci_id) in enumerate([
                ("8086", "030000", "b082"), ("8086", "038000", "e211"),
                ("8086", "030000", "e222"), ("8086", "030000", "e223"),
                ("8086", "060000", "4321"), ("1002", "030000", "1234"),
            ]):
                slot = root / f"0000:0{n}:00.0"
                slot.mkdir()
                for key, value in (("vendor", vendor), ("class", kind), ("device", pci_id)):
                    (slot / key).write_text("0x" + value)
            proc = run("arc_inventory.py", "--sysfs", str(root))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rows = json.loads(proc.stdout)["devices"]
            self.assertEqual([d["model"] for d in rows], ["Arc B390", "Arc Pro B60", "Arc Pro B65", "Arc Pro B70"])
            self.assertTrue(all(d["numa_node"] is None and d["current_link_speed"] is None for d in rows))

    def test_roofline_uses_the_slowest_rank_and_observed_yield(self):
        args = ("--rank", "2", "500", "--rank", "2", "400")
        base = json.loads(run("rank_roofline.py", *args).stdout)
        self.assertEqual(base["critical_rank_zero_based"], 1)
        self.assertEqual(base["memory_ms_per_step"], 5)
        self.assertNotIn("memory_only_output_tokens_per_s", base)
        full = json.loads(run("rank_roofline.py", *args, "--tokens-per-step", "3").stdout)
        self.assertEqual(full["memory_only_output_tokens_per_s"], 600)
        self.assertNotEqual(run("rank_roofline.py", "--rank", "2", "0").returncode, 0)

    def test_roofline_compute_and_ridge_point_classification(self):
        # Critical rank = rank 1 (2 GB @ 400 GB/s -> 5.0 ms memory floor, ridge = 250 FLOP/B @ 100 TFLOP/s)
        mem_bound = json.loads(run(
            "rank_roofline.py", "--rank", "2", "500", "--rank", "2", "400",
            "--flops-per-step", "100", "--peak-tflops", "100", "--tokens-per-step", "2",
        ).stdout)
        self.assertEqual(mem_bound["bound"], "memory")
        self.assertAlmostEqual(mem_bound["arithmetic_intensity_flop_per_byte"], 50.0)
        self.assertAlmostEqual(mem_bound["ridge_point_flop_per_byte"], 250.0)
        self.assertAlmostEqual(mem_bound["compute_ms_per_step"], 1.0)
        self.assertAlmostEqual(mem_bound["roofline_ms_per_step"], 5.0)
        self.assertAlmostEqual(mem_bound["roofline_output_tokens_per_s"], 400.0)

        comp_bound = json.loads(run(
            "rank_roofline.py", "--rank", "2", "400",
            "--flops-per-step", "1000", "--peak-tflops", "100", "--tokens-per-step", "1",
        ).stdout)
        self.assertEqual(comp_bound["bound"], "compute")
        self.assertAlmostEqual(comp_bound["compute_ms_per_step"], 10.0)
        self.assertAlmostEqual(comp_bound["roofline_ms_per_step"], 10.0)
        self.assertAlmostEqual(comp_bound["roofline_output_tokens_per_s"], 100.0)

        # Partial compute arguments must fail cleanly
        self.assertNotEqual(run("rank_roofline.py", "--rank", "2", "400", "--flops-per-step", "100").returncode, 0)

    def test_xe2_occupancy_models_grf_slm_and_tail_warnings(self):
        # 256 work-items @ SIMD16 = 16 subgroups/WG; 4 WGs fit in 64 slots -> 100% occupancy
        full = json.loads(run("xe2_occupancy.py", "--wg-size", "256", "--subgroup-size", "16", "--grf-mode", "128").stdout)
        self.assertEqual(full["subgroups_per_wg"], 16)
        self.assertEqual(full["active_wgs_per_xecore"], 4)
        self.assertEqual(full["occupancy_pct"], 100.0)
        self.assertEqual(full["limiting_factors"], ["thread_slots"])
        self.assertEqual(full["warnings"], [])

        # Large GRF mode (256 regs) caps Xe2-core to 32 subgroups -> 2 WGs -> 50% occupancy
        large_grf = json.loads(run("xe2_occupancy.py", "--wg-size", "256", "--grf-mode", "256").stdout)
        self.assertEqual(large_grf["active_wgs_per_xecore"], 2)
        self.assertEqual(large_grf["occupancy_pct"], 50.0)
        self.assertEqual(large_grf["limiting_factors"], ["grf_mode"])

        # 64 KB SLM per WG caps Xe2-core (128 KB max) to 2 WGs -> 50% occupancy (SLM-limited)
        slm_cap = json.loads(run("xe2_occupancy.py", "--wg-size", "256", "--slm-kb", "64").stdout)
        self.assertEqual(slm_cap["active_wgs_per_xecore"], 2)
        self.assertEqual(slm_cap["occupancy_pct"], 50.0)
        self.assertEqual(slm_cap["limiting_factors"], ["slm"])

        # Unaligned WG size emits a partial-lane warning; SLM > 128 KB cannot launch
        unaligned = json.loads(run("xe2_occupancy.py", "--wg-size", "20", "--subgroup-size", "16").stdout)
        self.assertTrue(any("not a multiple" in w for w in unaligned["warnings"]))
        too_much_slm = json.loads(run("xe2_occupancy.py", "--wg-size", "256", "--slm-kb", "192").stdout)
        self.assertEqual(too_much_slm["active_wgs_per_xecore"], 0)
        self.assertEqual(too_much_slm["limiting_factors"], ["slm_exceeds_xecore_limit"])

    def test_xforge_detect_handles_absent_and_installed_stacks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            empty_bin = root / "empty"
            empty_bin.mkdir()
            empty_cache = root / "cache"
            absent = json.loads(
                run(
                    "xforge_detect.py",
                    "--search-path", str(empty_bin),
                    "--cache-dir", str(empty_cache),
                    "--no-probe",
                ).stdout
            )
            self.assertFalse(absent["installed"])
            self.assertEqual(absent["recommended_modes"], ["manual_arc_skill_loop"])

            full_bin = root / "bin"
            full_bin.mkdir()
            for name in ("x-forge", "x-forge-skill", "x-forge-mcp", "ocloc", "claude", "unitrace"):
                exe = full_bin / name
                if name == "unitrace":
                    exe.write_text("#!/bin/sh\necho 'EuStallSampling'\n")
                else:
                    exe.write_text("#!/bin/sh\nexit 0\n")
                exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
            cal_dir = empty_cache / "calibration"
            cal_dir.mkdir(parents=True)
            (cal_dir / "b70.json").write_text("{}\n")

            present = json.loads(
                run(
                    "xforge_detect.py",
                    "--search-path", str(full_bin),
                    "--cache-dir", str(empty_cache),
                ).stdout
            )
            self.assertTrue(present["installed"])
            self.assertTrue(present["capabilities"]["external_host_bridge"])
            self.assertTrue(present["capabilities"]["model_run"])
            self.assertTrue(present["capabilities"]["mcp_server"])
            self.assertFalse(present["capabilities"]["opencl_builtin"])
            self.assertTrue(present["capabilities"]["unitrace_eu_stall"])
            self.assertFalse(present["capabilities"]["unitrace_compute_basic"])
            self.assertIn("xforge_external_host_bridge", present["recommended_modes"])
            self.assertIn("xforge_model_run", present["recommended_modes"])
            self.assertTrue(any("libigdml" in note for note in present["notes"]))
            self.assertEqual(len(present["calibrations"]), 1)
