"""Unit tests for migrated frontend netlist analysis, WL deduplication, STA parsing, and path provenance."""
from __future__ import annotations

import unittest

from cross_r2g.frontend import CoarseNetlist, MappedNetlist, parse_mapped_sta_output, trace_routed_paths


class TestFrontendAndProvenance(unittest.TestCase):
    def setUp(self) -> None:
        self.lib = {
            "NAND2_X1": {"area": 0.798, "seq": None, "pins": {"A1": "input", "A2": "input", "ZN": "output"}},
            "INV_X1": {"area": 0.532, "seq": None, "pins": {"A": "input", "ZN": "output"}},
        }

    def _make_mapped_and_gate(self, inst_nand: str, inst_inv: str, wire_bit: int) -> dict:
        return {
            "modules": {
                "and2_top": {
                    "ports": {
                        "a": {"direction": "input", "bits": [2]},
                        "b": {"direction": "input", "bits": [3]},
                        "y": {"direction": "output", "bits": [5]},
                    },
                    "cells": {
                        inst_nand: {
                            "type": "NAND2_X1",
                            "connections": {"A1": [2], "A2": [3], "ZN": [wire_bit]},
                        },
                        inst_inv: {
                            "type": "INV_X1",
                            "connections": {"A": [wire_bit], "ZN": [5]},
                        },
                    },
                    "netnames": {
                        "mid": {"bits": [wire_bit], "hide_name": 0, "attributes": {"src": "rtl.v:4.8-4.18"}},
                    },
                }
            }
        }

    def test_wl_fingerprint_ignores_instance_and_net_renaming(self) -> None:
        m1 = MappedNetlist(self._make_mapped_and_gate("u_n1", "u_i1", 10), "and2_top", self.lib)
        m2 = MappedNetlist(self._make_mapped_and_gate("abc_99", "abc_42", 77), "and2_top", self.lib)
        self.assertEqual(m1.logic_depth(), 2)
        self.assertEqual(m1.fingerprint(), m2.fingerprint())

    def test_sta_parser_rejects_unconstrained_1e30_slack(self) -> None:
        bad_log = (
            "S2G_CHECK_SETUP_BEGIN\nWarning: There is 1 unconstrained endpoint.\nS2G_CHECK_SETUP_END\n"
            "S2G_ENDPOINTS 1\nS2G_SETUP_WS 1e+30\nS2G_HOLD_WS 1e+30\nS2G_SETUP_TNS 0.0\n"
            "S2G_SLEW_COUNT 0\nS2G_CAP_COUNT 0\nS2G_FANOUT_COUNT 0\nS2G_STA_COMPLETE\n"
        )
        parsed = parse_mapped_sta_output(bad_log, '{"checks": []}', {"exit_code": 0, "timed_out": False})
        self.assertEqual(parsed["status"], "UNKNOWN")
        self.assertIsNone(parsed["setup_ws"])

    def test_coarse_cone_and_routed_path_provenance(self) -> None:
        coarse = {
            "modules": {
                "and2_top": {
                    "cells": {
                        "$and$1": {
                            "type": "$logic_and",
                            "port_directions": {"A": "input", "B": "input", "Y": "output"},
                            "connections": {"A": [2], "B": [3], "Y": [5]},
                            "attributes": {"src": "/tmp/work/rtl.v:6.12-6.20"},
                        }
                    },
                    "netnames": {
                        "mid": {"bits": [10], "hide_name": 0, "attributes": {"src": "rtl.v:4.8-4.18"}},
                        "y": {"bits": [5], "hide_name": 0, "attributes": {"src": "rtl.v:2.20-2.21"}},
                    },
                }
            }
        }
        cand = {
            "modules": {
                "and2_top": {
                    "netnames": {
                        "mid": {"bits": [10], "hide_name": 0, "attributes": {"src": "rtl.v:4.8-4.18"}},
                    }
                }
            }
        }
        mapped = self._make_mapped_and_gate("u_n1", "u_i1", 10)
        final = self._make_mapped_and_gate("u_n1", "u_i1", 10)
        # Simulate resizer upsizing INV_X1 -> INV_X2 and adding a physical buffer
        final["modules"]["and2_top"]["cells"]["u_i1"]["type"] = "INV_X2"
        final["modules"]["and2_top"]["cells"]["repeater_1"] = {
            "type": "BUF_X2",
            "connections": {"A": [10], "Z": [99]},
        }
        paths = [
            {
                "startpoint": "a[0]",
                "endpoint": "y[0]",
                "slack": -0.05e-9,
                "source_path": [
                    {"pin": "u_n1/ZN", "arrival": 0.03e-9},
                    {"pin": "u_i1/ZN", "arrival": 0.06e-9},
                    {"pin": "repeater_1/Z", "arrival": 0.08e-9},
                ],
            }
        ]
        regions = [{"id": "core_logic", "file": "rtl.v", "first_line": 3, "last_line": 8}]
        traced = trace_routed_paths(paths, mapped, final, coarse, cand, "and2_top", regions)
        self.assertEqual(traced["coverage"]["surviving_instance_pins"], 2)
        self.assertEqual(traced["coverage"]["physical_only_pins"], 1)
        self.assertEqual(traced["coverage"]["signal_associated_pins"], 1)
        self.assertEqual(traced["paths"][0]["endpoint_cone"]["region_ids"], ["core_logic"])
        cn = CoarseNetlist(coarse, "and2_top")
        self.assertEqual(cn.cone_sources("y")["confidence"], "high")


if __name__ == "__main__":
    unittest.main()
