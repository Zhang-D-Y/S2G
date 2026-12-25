"""Flat connectivity diagnostic only. Never supplies an antenna or LVS verdict."""
import json
import sys
import time
from pathlib import Path

import klayout.db as db


def measure(path, split):
    t = time.monotonic()
    layout = db.Layout()
    layout.read(str(path))
    top = layout.top_cell()

    def layer(number):
        index = layout.find_layer(number, 0)
        return db.Region() if index is None else db.Region(top.begin_shapes_rec(index))

    # Ruby '&' has lower precedence than '-'. Register before connecting.
    poly, active = layer(9), layer(1)
    diode = layer(4) & (active - layer(3))
    if split:
        diode = diode - poly
    probe = db.LayoutToNetlist(top.name, layout.dbu)
    probe.threads = 2
    layers = dict(poly=poly, gate=poly & active, diode=diode, contact=layer(10))
    del active, poly, diode
    for i in range(1, 11):
        layers[f"M{i}"] = layer(9 + i*2)
        if i < 10:
            layers[f"V{i}"] = layer(10 + i*2)
    idx = {}
    for key, region in layers.items():
        idx[key] = probe.register(region, key)
        probe.connect(region)
    edges = [("gate","poly"), ("poly","contact"), ("contact","M1"), ("diode","contact")]
    for i in range(1, 10):
        edges.extend([(f"M{i}", f"V{i}"), (f"V{i}", f"M{i+1}")])
    for a, b in edges:
        probe.connect(layers[a], layers[b])
    start = time.monotonic()
    print("begin extraction", round(start-t, 3), flush=True)
    probe.extract_netlist()
    end = time.monotonic()
    circuit = probe.netlist().top_circuit()
    ranked = []
    total = 0
    for net in circuit.each_net():
        n = probe.polygons_of_net(net, idx["contact"], False).count()
        total += n
        ranked.append((n, net.cluster_id, net))
    biggest = []
    for size, cluster, net in sorted(ranked, key=lambda x: x[:2], reverse=True)[:8]:
        counts = {k:probe.polygons_of_net(net, idx[k], False).count()
                  for k in ("gate","M1","M2","M4","M7","M10","diode")}
        biggest.append(dict(cluster=cluster, contacts=size, shapes=counts))
    return dict(top=top.name, split_diffusion=split, nets=len(ranked), contacts=total,
                largest_by_contacts=biggest, prepare_s=start-t, extraction_s=end-start,
                wall_s=time.monotonic()-t, strict_admission=False)


def group_layout(path, output, pitch_um=40):
    # Keep complete shapes and instances in identity-transformed child cells.
    # No clipping and no independent per-tile net extraction.
    design = db.Layout()
    design.read(str(path))
    top = design.top_cell()
    pitch = round(pitch_um/design.dbu)
    bins = {}

    def bucket(box):
        c = box.center()
        key = c.x//pitch, c.y//pitch
        if key not in bins:
            name = "R2G_BIN_%d_%d" % key
            if design.cell(name) is not None:
                raise ValueError("helper cell collision")
            bins[key] = design.create_cell(name)
        return bins[key]

    for inst in top.each_inst():
        bucket(inst.bbox()).insert(inst.cell_inst, inst.prop_id)
    top.clear_insts()
    for li in design.layer_indexes():
        shapes = top.shapes(li)
        for shape in shapes.each():
            bucket(shape.bbox()).shapes(li).insert(shape)
        shapes.clear()
    for cell in bins.values():
        top.insert(db.CellInstArray(cell.cell_index(), db.Trans()))
    design.write(str(output))
    del top, bins, design
    out = db.Layout()
    out.read(str(output))
    n = out.top_cell().child_instances()
    out.top_cell().flatten(1, True)
    reference = db.Layout()
    reference.read(str(path))
    if n < 2 or out.dbu != reference.dbu or not db.LayoutDiff().compare(
            reference.top_cell(), out.top_cell(), 0, 0):
        raise ValueError("helper level changed the layout")
    return dict(exact_compare=True, bins=n, pitch_um=pitch_um)


if __name__ == "__main__":
    mode, src, *args = sys.argv[1:]
    if mode not in ("group", "original", "cut"):
        raise ValueError(mode)
    r = group_layout(Path(src), Path(args[0])) if mode == "group" else measure(Path(src), mode=="cut")
    print(json.dumps(r))
