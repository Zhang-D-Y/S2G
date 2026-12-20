"""Prepare a temporary GDS and check it against independently expanded via instances."""
import json
from pathlib import Path
import sys

import klayout.db as db


def check(value, message):
    if not value:
        raise ValueError(message)


def expand(source, out):
    layout=db.Layout()
    layout.read(str(source))
    top=layout.top_cell()
    via={c.cell_index() for c in layout.each_cell() if c.name.startswith("VIA_")}
    check(via and top.cell_index() not in via,"unexpected top or no vias")
    check(all(not c.child_instances() for c in layout.each_cell() if c!=top),
          "expected one-level ORFS layout")
    for idx in via:
        cell=layout.cell(idx)
        for li in layout.layer_indexes():
            for shape in cell.shapes(li).each():
                check((shape.is_box() or shape.is_polygon()) and not shape.prop_id,
                      "unsupported via shape or property")
    # Only unmapped leaf cells are expanded by copy_tree_shapes.
    target=db.Layout()
    target.dbu=layout.dbu
    mapping=db.CellMapping()
    cells={}
    for c in layout.each_cell():
        if c.cell_index() not in via:
            cells[c.cell_index()]=target.create_cell(c.name)
            mapping.map(c.cell_index(),cells[c.cell_index()].cell_index())
    dest=cells[top.cell_index()]
    via_count=kept=0
    for inst in top.each_inst():
        if inst.cell_index in via:
            check(not inst.prop_id,"via instance property would be lost")
            via_count+=inst.cell_inst.size()
        else:
            arr=inst.cell_inst
            arr.cell_index=cells[inst.cell_index].cell_index()
            dest.insert(arr,target.properties_id(inst.properties()) if inst.prop_id else 0)
            kept+=arr.size()
    check(via_count and kept,"missing via or functional hierarchy")
    target.copy_tree_shapes(layout,mapping)
    target.write(str(out))
    del mapping, cells, dest, target
    # Cross-check by native one-level flatten of just the via references.
    # Keep the original hierarchy, instance transforms and all labels elsewhere.
    kept_insts=[]
    via_insts=[]
    for inst in top.each_inst():
        if inst.cell_index in via:
            via_insts.append(inst.cell_inst)
        else:
            kept_insts.append((inst.cell_inst,inst.prop_id))
    top.clear_insts()
    for arr in via_insts:
        top.insert(arr)
    del via_insts
    top.flatten(1,True)
    for arr,prop in kept_insts:
        top.insert(arr,prop)
    del kept_insts
    check_layout(top,out)
    return dict(via_instances=via_count,kept_instances=kept,via_cells=len(via),
                top=top.name,dbu=layout.dbu,exact_compare=True)


def check_layout(reference,output):
    actual=db.Layout()
    actual.read(str(output))
    check(actual.dbu==reference.layout().dbu and actual.top_cell().name==reference.name and
          db.LayoutDiff().compare(reference,actual.top_cell(),0,0),"layout changed during via expansion")


if __name__=="__main__":
    print(json.dumps(expand(Path(sys.argv[1]),Path(sys.argv[2]))))
