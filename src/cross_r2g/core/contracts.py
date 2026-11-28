"""Specification contracts, review attestations, and static RTL policy guards."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, Iterable, List

from .utils import canonical_identity, read_json, require, sha256_file, utc_stamp, write_json

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
REQUIRED_SPEC_FIELDS = (
    "design_family",
    "top",
    "ports",
    "behavior",
    "arithmetic",
    "clocks",
    "resets",
    "latency_cycles",
    "throughput",
    "protocol",
    "legal_inputs",
    "parameters",
    "verification",
    "requirements",
    "open_questions",
)

RTL_POLICY_V1: Dict[str, Any] = {
    "version": "s2g.rtl-policy.v1",
    "allowed_system_functions": [],
    "max_modules": 1,
}
RTL_POLICY_V2: Dict[str, Any] = {
    "version": "s2g.rtl-policy.v2",
    "allowed_system_functions": ["$signed", "$unsigned"],
    "max_modules": 8,
}
PURE_CASTS = {"$signed", "$unsigned"}
PROOF_RESERVED_NAMES = {"gold", "gate", "miter"}


def validate_spec(spec: Dict[str, Any]) -> str:
    require(spec.get("schema") in ("s2g.spec.v1", "cross_r2g.spec.v1"), "unsupported spec schema")
    require(all(k in spec for k in REQUIRED_SPEC_FIELDS), "spec missing required contract fields")
    require(IDENT.fullmatch(spec["top"]) is not None, "unsafe top module name")
    require(spec["design_family"] and spec["requirements"] and spec["behavior"], "empty family/behavior/requirements")
    require(isinstance(spec["ports"], dict) and spec["ports"], "ports required")
    for name, p in spec["ports"].items():
        require(
            IDENT.fullmatch(name)
            and p["direction"] in ("input", "output")
            and isinstance(p["width"], int)
            and p["width"] > 0
            and isinstance(p["signed"], bool),
            f"invalid port declaration: {name}",
        )
    ver = spec["verification"]
    require(ver.get("pass_marker") and ver.get("tb_top"), "TB evidence contract required")
    require(ver.get("reference_origin") and ver.get("test_origin"), "verification provenance required")
    require(ver.get("minimum_checks", 0) > 0, "minimum_checks must be > 0")
    return canonical_identity(spec)


def create_spec_review(spec_path: str | Path, reviewer: str, expected_hash: str, demo: bool = False) -> Dict[str, Any]:
    spec = read_json(spec_path)
    sha = validate_spec(spec)
    require(sha == expected_hash, "spec hash differs from reviewed content")
    require(not spec["open_questions"], "unresolved specification questions")
    require(reviewer.strip(), "reviewer required")
    rec = {
        "schema": "s2g.review.v1",
        "spec_hash": sha,
        "reviewer": reviewer,
        "scope": "builtin_demo" if demo else "user_attestation",
        "reviewed_at": utc_stamp(),
    }
    write_json(str(spec_path) + ".review.json", rec)
    return rec


def resolve_rtl_policy(ctx: Dict[str, Any] | None = None) -> Dict[str, Any]:
    policy = (ctx or {}).get("rtl_policy", RTL_POLICY_V2)
    require(
        set(policy["allowed_system_functions"]) <= PURE_CASTS and policy["max_modules"] >= 1,
        "unsupported rtl_policy (only side-effect-free casts allowed)",
    )
    return policy


def extract_module_names(verilog_text: str) -> List[str]:
    clean = re.sub(r"/\*.*?\*/|//[^\n]*", "", verilog_text, flags=re.S)
    return re.findall(r"\bmodule\s+([A-Za-z_]\w*)", clean)


def check_rtl_policy_violation(
    verilog_text: str,
    top: str,
    policy: Dict[str, Any] | None = None,
    reserved_names: Iterable[str] = (),
) -> str | None:
    """Return None if candidate Verilog obeys static synthesis/safety rules, else violation reason."""
    pol = policy or RTL_POLICY_V2
    require(set(pol["allowed_system_functions"]) <= PURE_CASTS and pol["max_modules"] >= 1, "invalid rtl_policy")
    clean = re.sub(r"/\*.*?\*/|//[^\n]*", "", verilog_text, flags=re.S)
    clean = re.sub(r"`timescale[^\n]*", "", clean)
    mods = re.findall(r"\bmodule\s+([A-Za-z_]\w*)", clean)
    if top not in mods:
        return f"top module {top} missing; found {mods}"
    if len(mods) > pol["max_modules"]:
        return f"{len(mods)} modules exceed contract limit of {pol['max_modules']}"
    if len(set(mods)) != len(mods):
        return f"duplicate module names: {mods}"
    clash = sorted((set(mods) - {top}) & (set(reserved_names) | PROOF_RESERVED_NAMES | {top}))
    if clash:
        return f"helper module names collide with frozen or proof modules: {clash}"
    for pattern, kind in (
        (r"`\w+", "compiler directive"),
        (r"\(\*(?!\s*\))", "synthesis attribute"),
        (r"\binitial\b", "initial block"),
        (r"#\s*\d", "simulation delay"),
    ):
        m = re.search(pattern, clean)
        if m:
            return f"{kind} is not allowed: {m.group(0)}"
    bad = sorted({f for f in re.findall(r"\$\w+", clean) if f not in pol["allowed_system_functions"]})
    if bad or re.search(r"\$(?!\w)", clean):
        return f"system task/function is not allowed: {bad or ['$']}"
    return None
