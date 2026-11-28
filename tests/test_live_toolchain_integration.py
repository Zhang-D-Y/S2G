"""Live integration tests against the bootstrapped user-space r2g-env toolchain and 5 ORFS PDKs."""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from cross_r2g.adapters import BoundPaths
from cross_r2g.core import clean_tool_env, read_json
from cross_r2g.frontend import CoarseNetlist, MappedNetlist, parse_liberty_cells
from cross_r2g.pdk import extract_pdk_anchor_from_collateral
from cross_r2g.verify import synthesize_and_prove_mapped, verify_combinational_candidate


class TestLiveToolchainIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = BoundPaths.load()
        cls.pins = cls.paths.resolve_pinned_tools()
        orfs_root = cls.pins.get("ORFS_ROOT")
        if not orfs_root or not Path(orfs_root).is_dir():
            raise unittest.SkipTest("user-space r2g-env toolchain not configured in paths.local.json")
        cls.orfs_platforms = Path(orfs_root) / "flow" / "platforms"

    def test_extract_real_pdk_anchors_across_five_nodes(self) -> None:
        collateral = {
            "gf180": (
                self.orfs_platforms / "gf180/lib/gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib.gz",
                self.orfs_platforms / "gf180/lef/gf180mcu_5LM_1TM_9K_7t_tech.lef",
                ["gf180mcu_fd_sc_mcu7t5v0__inv_1"],
            ),
            "sky130hd": (
                self.orfs_platforms / "sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
                self.orfs_platforms / "sky130hd/lef/sky130_fd_sc_hd.tlef",
                ["sky130_fd_sc_hd__inv_1"],
            ),
            "sky130hs": (
                self.orfs_platforms / "sky130hs/lib/sky130_fd_sc_hs__tt_025C_1v80.lib",
                self.orfs_platforms / "sky130hs/lef/sky130_fd_sc_hs.tlef",
                ["sky130_fd_sc_hs__inv_1"],
            ),
            "nangate45": (
                self.orfs_platforms / "nangate45/lib/NangateOpenCellLibrary_typical.lib",
                self.orfs_platforms / "nangate45/lef/NangateOpenCellLibrary.tech.lef",
                ["INV_X1"],
            ),
            "asap7": (
                self.orfs_platforms / "asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz",
                self.orfs_platforms / "asap7/lef/asap7_tech_1x_201209.lef",
                ["INVx1_ASAP7_75t_R"],
            ),
        }
        anchors = {}
        for pdk, (lib_p, lef_p, invs) in collateral.items():
            self.assertTrue(lib_p.is_file(), f"missing {lib_p}")
            self.assertTrue(lef_p.is_file(), f"missing {lef_p}")
            a = extract_pdk_anchor_from_collateral(pdk, lib_p, lef_p, inv_candidates=invs)
            self.assertEqual(len(a.conditioning_vector()), 6)
            anchors[pdk] = a

        # Physical sanity across technology generations: 180nm > 130nm > 45nm
        self.assertGreater(anchors["gf180"].inv1_area_um2, anchors["sky130hd"].inv1_area_um2)
        self.assertGreater(anchors["sky130hd"].inv1_area_um2, anchors["nangate45"].inv1_area_um2)
        self.assertAlmostEqual(anchors["nangate45"].gcell_pitch_um, 2.1, places=2)
        self.assertAlmostEqual(anchors["sky130hd"].gcell_pitch_um, 6.9, places=2)

    def test_live_combinational_verify_synth_and_wl_dedup(self) -> None:
        bench = self.paths.repo_root / "assets" / "benchmarks" / "adder8"
        spec = read_json(bench / "spec.json")
        tools = {
            "yosys": self.pins["YOSYS_EXE"],
            "iverilog": self.pins["IVERILOG_EXE"],
            "vvp": self.pins["VVP_EXE"],
        }
        lib_path = self.orfs_platforms / "nangate45/lib/NangateOpenCellLibrary_typical.lib"

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_adder8"
            v_res = verify_combinational_candidate(
                run_dir=run_dir,
                candidate_rtl=bench / "ripple.v",
                reference_rtl=bench / "golden.v",
                tb_verilog=bench / "tb.v",
                spec=spec,
                tools=tools,
            )
            self.assertEqual(v_res["status"], "PASS")

            s_res = synthesize_and_prove_mapped(
                run_dir=run_dir,
                candidate_rtl=bench / "ripple.v",
                reference_rtl=bench / "golden.v",
                top=spec["top"],
                yosys_exe=tools["yosys"],
                liberty_path=lib_path,
                tiehi=("LOGIC1_X1", "Z"),
                tielo=("LOGIC0_X1", "Z"),
                buffer_cell=("BUF_X1", "A", "Z"),
                dont_use=("TAPCELL_X1", "FILLCELL_X1", "AOI211_X1", "OAI211_X1"),
            )
            self.assertEqual(s_res["mapped_proof"], "PASS")

            lib_cells = parse_liberty_cells(lib_path)
            mapped = MappedNetlist(read_json(run_dir / "mapped.json"), spec["top"], lib_cells)
            coarse = CoarseNetlist(read_json(run_dir / "coarse.json"), spec["top"])
            self.assertGreater(mapped.logic_depth(), 0)
            self.assertEqual(len(mapped.fingerprint()), 24)
            self.assertEqual(coarse.state_cell_count(), 0)

    def test_live_openroad_and_pyg_environment(self) -> None:
        r_or = subprocess.run(
            [self.pins["OPENROAD_EXE"], "-version"],
            capture_output=True,
            text=True,
            env=clean_tool_env(),
            timeout=15,
        )
        self.assertEqual(r_or.returncode, 0)
        self.assertIn("26Q3", r_or.stdout + r_or.stderr)

        r_pyg = subprocess.run(
            [self.pins["R2G_GRAPH_PYTHON"], "-c", "import torch, torch_geometric, pandas; print('OK')"],
            capture_output=True,
            text=True,
            env=clean_tool_env(),
            timeout=20,
        )
        self.assertEqual(r_pyg.returncode, 0)
        self.assertIn("OK", r_pyg.stdout)


if __name__ == "__main__":
    unittest.main()
