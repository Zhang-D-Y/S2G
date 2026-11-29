"""Unit tests for 5-PDK physical anchor extraction and Cross-PDK HeteroData tensor transformation."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.pdk import DEFAULT_APPROX_ANCHORS, PDKAnchor, load_pdk_anchors, resolve_pdk_anchor

try:
    import torch
    from torch_geometric.data import HeteroData
    from cross_r2g.pdk.tensor_transform import (
        CANONICAL_GLOBAL_SCHEMA,
        CANONICAL_NODE_SCHEMAS,
        CrossPDKTensorTransform,
        SPATIAL_EDGE_TYPE,
        TRANSFORMED_NODE_DIMS,
        assert_cross_pdk_clean,
    )
    HAS_TORCH_PYG = True
except ImportError:
    HAS_TORCH_PYG = False


def _make_synthetic_r2g2_heterograph(anchor: PDKAnchor, stage: str = "cts") -> "HeteroData":
    """Construct a synthetic R2G2.0 v3 HeteroData scaled by `anchor` physical constants."""
    a0 = anchor.inv1_area_um2
    p0 = anchor.gcell_pitch_um
    c0 = anchor.inv1_input_cap_ff
    tau0 = anchor.fo4_delay_ns

    g = HeteroData()
    g["prediction_stage"] = stage
    g["design_name"] = "synth_unit_case"
    g["global_feature_schema"] = list(CANONICAL_GLOBAL_SCHEMA)
    g["global_features"] = torch.tensor([[
        4.0, 5.0, 2.0, 1.5,
        20.0 * p0 if stage != "floorplan" else float("nan"),
        20.0 * p0 if stage != "floorplan" else float("nan"),
        400.0 * a0 if stage != "floorplan" else float("nan"),
        2000.0,  # dbu_per_um (must be scrubbed!)
        float("nan"), 1.0, 0.50,
        1.0,  # abc_area placeholder
        12.0 * c0,
        anchor.vdd_v,  # v_nom (must be scrubbed!)
        1.0 / (40.0 * tau0 * 1e-9),
        1.0,
        40.0 * tau0, 40.0 * tau0, 40.0 * tau0,
    ]], dtype=torch.float32)

    # 3 gates: row 2 is unplaced (NaN coords/orientation/congestion)
    gx = torch.zeros((3, 30), dtype=torch.float32)
    for i in range(3):
        placed = (stage != "floorplan") and (i < 2)
        gx[i, 0:4] = (float(i + 1) * 2.0 * p0) if placed else float("nan")
        gx[i, 4:6] = 0.25 * (i + 1) if placed else float("nan")
        gx[i, 6] = float(10 + i)           # cell_type_id (MUST BE SCRUBBED)
        gx[i, 7] = float(i % 4)            # cell_function_id
        gx[i, 8] = 1.0 if i == 0 else 0.0
        gx[i, 13] = 2.0
        gx[i, 14] = (3.0 + i) * a0         # cell_area_um2
        gx[i, 15] = 999.0 * (i + 1)        # cell_leakage_power (MUST BE SCRUBBED)
        gx[i, 16] = 1.0
        gx[i, 17:19] = float(i + 1)
        gx[i, 19] = 1.0
        gx[i, 20] = 1.0 if placed else float("nan")
        gx[i, 21] = 1.0 if placed else float("nan")
        gx[i, 22] = 1.0 if placed else 0.0
        gx[i, 23:28] = 0.4 if placed else float("nan")
        gx[i, 28] = 1.0 if placed else 0.0
        gx[i, 29] = 12345.0                # graph_id (MUST BE SCRUBBED)
    g["gate"].x = gx
    g["gate"].x_schema = list(CANONICAL_NODE_SCHEMAS["gate"])
    g["gate"].y = torch.tensor([[0.25, float("nan")], [0.45, float("nan")], [float("nan"), float("nan")]])
    g["gate"].y_valid_mask = torch.tensor([[True, False], [True, False], [False, False]])

    nx = torch.zeros((2, 28), dtype=torch.float32)
    nx[:, 0] = 0.0
    nx[:, 1:5] = 2.0
    nx[:, 7] = 1.0
    nx[:, 8] = 4.0 * c0
    nx[:, 9:12] = (5.0 * p0) if stage != "floorplan" else float("nan")
    nx[:, 12:15] = 1.0
    nx[:, 17:20] = 1.0
    nx[:, 21] = 1.0
    nx[:, 22:25] = (5.0 * p0) if stage != "floorplan" else float("nan")
    nx[:, 25:27] = 1.0 if stage != "floorplan" else 0.0
    nx[:, 27] = 12345.0
    g["net"].x = nx
    g["net"].x_schema = list(CANONICAL_NODE_SCHEMAS["net"])
    g["net"].y = torch.tensor([[12.0 * p0, 0.004 * c0], [20.0 * p0, 0.008 * c0]])
    g["net"].y_valid_mask = torch.ones((2, 2), dtype=torch.bool)

    iox = torch.zeros((2, 30), dtype=torch.float32)
    iox[:, 0:2] = (3.0 * p0) if stage != "floorplan" else float("nan")
    iox[:, 2:4] = 0.5 if stage != "floorplan" else float("nan")
    iox[:, 4:8] = (2.0 * p0) if stage != "floorplan" else float("nan")
    iox[:, 8] = 1.0 if stage != "floorplan" else 0.0
    iox[:, 9] = 1.0
    iox[:, 10] = 2.0
    iox[:, 16] = 1.0
    iox[:, 17] = 40.0 * tau0
    iox[:, 18] = 1.0 * tau0
    iox[:, 19] = 1.0
    iox[:, 20:22] = 2.0 * tau0
    iox[:, 22] = 1.0
    iox[:, 23] = 5.0  # pin_layer_id (MUST BE SCRUBBED)
    iox[:, 24:26] = 1.0
    iox[:, 26] = 1.0
    iox[:, 28] = (4.0 * p0) if stage != "floorplan" else float("nan")
    iox[:, 29] = 12345.0
    g["io_pin"].x = iox
    g["io_pin"].x_schema = list(CANONICAL_NODE_SCHEMAS["io_pin"])
    g["io_pin"].y = torch.tensor([[8.0 * tau0, 2.0 * tau0], [-1.5 * tau0, 1.0 * tau0]])
    g["io_pin"].y_valid_mask = torch.ones((2, 2), dtype=torch.bool)

    px = torch.zeros((4, 37), dtype=torch.float32)
    px[:, 0] = 1.0
    px[:, 1] = 2.0
    px[:, 2] = 1.0
    px[:, 3] = 1.5 * c0
    px[:, 4] = 5.0 * tau0
    px[:, 5] = 20.0 * c0
    px[:, 6] = 77.0  # cell_type_id (MUST BE SCRUBBED)
    px[:, 7] = 2.0
    px[:, 8] = 2.0
    px[:, 20] = 1.0
    px[:, 21] = 40.0 * tau0
    px[:, 22] = 1.0 * tau0
    px[:, 23] = 1.0
    px[:, 24:26] = 2.0
    px[:, 26] = 1.0
    px[:, 27:29] = (2.5 * p0) if stage != "floorplan" else float("nan")
    px[:, 29:31] = 0.4 if stage != "floorplan" else float("nan")
    px[:, 31:35] = (3.0 * p0) if stage != "floorplan" else float("nan")
    px[:, 35] = 1.0 if stage != "floorplan" else 0.0
    px[:, 36] = 12345.0
    g["pin"].x = px
    g["pin"].x_schema = list(CANONICAL_NODE_SCHEMAS["pin"])
    g["pin"].y = torch.tensor([[5.0 * tau0, 1.0 * tau0]] * 4)
    g["pin"].y_valid_mask = torch.ones((4, 2), dtype=torch.bool)

    g["gate", "has", "pin"].edge_index = torch.tensor([[0, 0, 1, 2], [0, 1, 2, 3]], dtype=torch.long)
    # col 0 = cell_type_id (MUST BE SCRUBBED), col 1 = pin_type_id
    g["gate", "has", "pin"].edge_attr = torch.tensor([[42.0, 1.0], [42.0, 2.0], [99.0, 1.0], [13.0, 3.0]])

    g["pin", "connects_to", "net"].edge_index = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 1]], dtype=torch.long)
    g["pin", "connects_to", "net"].edge_attr = torch.tensor([[1.0, 0.0], [2.0, 0.0], [1.0, 0.0], [3.0, 0.0]])

    g["io_pin", "connects_to", "net"].edge_index = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    g["io_pin", "connects_to", "net"].edge_attr = torch.tensor([[1.0, 0.0], [2.0, 0.0]])

    if stage == "cts":
        g[SPATIAL_EDGE_TYPE].edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        g[SPATIAL_EDGE_TYPE].edge_attr = torch.tensor([[1.5 * p0], [1.5 * p0]])

    # Supervision-only edges that MUST NEVER survive in message-passing edge_types
    g["net", "rc_coupling", "net"].edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    g["net", "rc_coupling", "net"].edge_attr = torch.zeros((2, 0), dtype=torch.float32)
    g["net", "rc_coupling", "net"].edge_y = torch.tensor([[0.01], [0.01]])
    g["pin", "rc_resistance", "pin"].edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    g["pin", "rc_resistance", "pin"].edge_attr = torch.zeros((1, 0), dtype=torch.float32)
    g["pin", "rc_resistance", "pin"].edge_y = torch.tensor([[15.0]])
    return g


class TestPDKAnchorsAndTransform(unittest.TestCase):
    def test_five_pdk_anchors_monotonic_scaling(self) -> None:
        anchors = load_pdk_anchors()
        for p in ("gf180", "sky130hd", "sky130hs", "nangate45", "asap7"):
            self.assertIn(p, anchors)
            self.assertEqual(len(anchors[p].conditioning_vector()), 6)
        # Physical node shrink monotonicity: 180nm > 130nm > 45nm > 7nm
        self.assertGreater(anchors["gf180"].inv1_area_um2, anchors["sky130hd"].inv1_area_um2)
        self.assertGreater(anchors["sky130hd"].inv1_area_um2, anchors["nangate45"].inv1_area_um2)
        self.assertGreater(anchors["nangate45"].inv1_area_um2, anchors["asap7"].inv1_area_um2)
        self.assertGreater(anchors["gf180"].fo4_delay_ns, anchors["sky130hd"].fo4_delay_ns)
        self.assertGreater(anchors["sky130hd"].fo4_delay_ns, anchors["nangate45"].fo4_delay_ns)
        self.assertGreater(anchors["nangate45"].fo4_delay_ns, anchors["asap7"].fo4_delay_ns)

    @unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric (r2g-graph env)")
    def test_zero_platform_vocab_leakage_bit_identical(self) -> None:
        anchor = resolve_pdk_anchor("nangate45")
        g1 = _make_synthetic_r2g2_heterograph(anchor, stage="cts")
        g2 = g1.clone()

        # Corrupt every forbidden platform-coupled column to huge adversarial numbers
        g2["global_features"][0, 7] = 999999.0   # dbu_per_um
        g2["global_features"][0, 13] = 88.0      # v_nom
        g2["gate"].x[:, 6] = 77777.0             # gate cell_type_id
        g2["gate"].x[:, 15] = 1e9                # gate cell_leakage_power
        g2["gate"].x[:, 29] = 999999.0           # gate graph_id
        g2["net"].x[:, 27] = 999999.0            # net graph_id
        g2["io_pin"].x[:, 23] = 555.0            # io_pin pin_layer_id
        g2["io_pin"].x[:, 29] = 999999.0         # io_pin graph_id
        g2["pin"].x[:, 6] = 66666.0              # pin host cell_type_id
        g2["pin"].x[:, 36] = 999999.0            # pin graph_id
        g2["gate", "has", "pin"].edge_attr[:, 0] = 44444.0  # gate->pin cell_type_id

        # Default transform catches corrupted `v_nom` (88V vs 1.1V) as a PVT corner mismatch
        with self.assertRaises(ValueError):
            CrossPDKTensorTransform(anchor, include_spatial_edges=True)(g2)

        # With corner voltage tolerance bypassed to isolate column-scrubbing invariance,
        # all mutated forbidden columns produce bit-identical output tensors!
        tf = CrossPDKTensorTransform(anchor, include_spatial_edges=True, check_vdd_tolerance_v=float("inf"))
        o1 = tf(g1)
        o2 = tf(g2)

        self.assertTrue(torch.equal(o1["global_x"], o2["global_x"]))
        for nt in TRANSFORMED_NODE_DIMS:
            self.assertTrue(torch.equal(o1[nt].x, o2[nt].x), f"Leakage detected in {nt}.x")
        for et in o1.edge_types:
            self.assertTrue(torch.equal(o1[et].edge_attr, o2[et].edge_attr), f"Leakage in {et}")

        # Supervision edges must be completely quarantined
        self.assertNotIn(("net", "rc_coupling", "net"), o1.edge_types)
        self.assertNotIn(("pin", "rc_resistance", "pin"), o1.edge_types)

        # Negative control: injecting a supervision relation into `o1` must fail `assert_cross_pdk_clean`
        corrupted = o1.clone()
        corrupted["net", "rc_coupling", "net"].edge_index = torch.zeros((2, 0), dtype=torch.long)
        corrupted["net", "rc_coupling", "net"].edge_attr = torch.zeros((0, 1), dtype=torch.float32)
        with self.assertRaises(AssertionError):
            assert_cross_pdk_clean(corrupted)

    @unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric (r2g-graph env)")
    def test_cross_pdk_dimensionless_invariance_gf180_vs_asap7(self) -> None:
        a_gf = DEFAULT_APPROX_ANCHORS["gf180"]
        a_a7 = DEFAULT_APPROX_ANCHORS["asap7"]
        g_gf = _make_synthetic_r2g2_heterograph(a_gf, stage="cts")
        g_a7 = _make_synthetic_r2g2_heterograph(a_a7, stage="cts")

        o_gf = CrossPDKTensorTransform(a_gf, include_spatial_edges=True)(g_gf)
        o_a7 = CrossPDKTensorTransform(a_a7, include_spatial_edges=True)(g_a7)

        self.assertTrue(torch.allclose(o_gf["global_x"], o_a7["global_x"], atol=1e-5))
        for nt in ("gate", "net", "io_pin", "pin"):
            self.assertTrue(torch.allclose(o_gf[nt].x, o_a7[nt].x, atol=1e-5), f"Scale drift in {nt}.x")
            self.assertTrue(torch.allclose(o_gf[nt].y_target, o_a7[nt].y_target, atol=1e-4))
        # Meanwhile `z_pdk` accurately differentiates 180nm planar vs 7nm FinFET
        self.assertFalse(torch.allclose(o_gf["z_pdk"], o_a7["z_pdk"]))


if __name__ == "__main__":
    unittest.main()
