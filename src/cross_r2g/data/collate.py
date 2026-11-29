"""Mini-batch collation for paired `(student=floorplan, teacher=cts)` HeteroData samples."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch
from torch_geometric.data import Batch


@dataclass
class PairedStageBatch:
    """Aligned PyG HeteroData mini-batch for cross-stage Teacher -> Student distillation."""

    student: Batch
    teacher: Batch
    sample_ids: List[str]
    design_names: List[str]
    design_families: List[str]
    platforms: List[str]
    pool_group_ids: List[str]
    strict_verdicts: List[str]
    synth_area_ges: List[float]
    candidate_rtl_hashes: List[str]

    @property
    def batch_size(self) -> int:
        return len(self.sample_ids)

    def to(self, device: torch.device | str) -> "PairedStageBatch":
        return PairedStageBatch(
            student=self.student.to(device),
            teacher=self.teacher.to(device),
            sample_ids=self.sample_ids,
            design_names=self.design_names,
            design_families=self.design_families,
            platforms=self.platforms,
            pool_group_ids=self.pool_group_ids,
            strict_verdicts=self.strict_verdicts,
            synth_area_ges=self.synth_area_ges,
            candidate_rtl_hashes=self.candidate_rtl_hashes,
        )


def collate_paired_stages(items: Sequence[Dict[str, Any]]) -> PairedStageBatch:
    """Collate paired Student and Teacher HeteroData while asserting exact row-level node alignment."""
    if not items:
        raise ValueError("Cannot collate an empty list of stage items")

    student_batch = Batch.from_data_list([it["student"] for it in items])
    teacher_batch = Batch.from_data_list([it["teacher"] for it in items])

    for nt in ("gate", "net", "io_pin", "pin"):
        if student_batch[nt].x.shape[0] != teacher_batch[nt].x.shape[0]:
            raise AssertionError(
                f"Batched node alignment broken for {nt}: "
                f"{student_batch[nt].x.shape[0]} vs {teacher_batch[nt].x.shape[0]}"
            )
        if not torch.equal(student_batch[nt].batch, teacher_batch[nt].batch):
            raise AssertionError(f"Batched graph assignment vector mismatch for {nt}")

    return PairedStageBatch(
        student=student_batch,
        teacher=teacher_batch,
        sample_ids=[str(it["sample_id"]) for it in items],
        design_names=[str(it["design_name"]) for it in items],
        design_families=[str(it["design_family"]) for it in items],
        platforms=[str(it["platform"]) for it in items],
        pool_group_ids=[
            str(it.get("pool_group_id", f"unverified_singleton:{it['sample_id']}"))
            for it in items
        ],
        strict_verdicts=[str(it.get("strict_verdict", "missing")) for it in items],
        synth_area_ges=[float(it.get("synth_area_ge", 0.0)) for it in items],
        candidate_rtl_hashes=[str(it.get("candidate_rtl_sha256") or it["sample_id"]) for it in items],
    )
