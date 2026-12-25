# Diagnostic E002 replay. A private copy of the same GRT database starts each arm.
read_liberty $::env(ECO_LIB)
read_db parent.odb
read_sdc $::env(ECO_SDC)
set_propagated_clock [all_clocks]
set ::env(MAX_ROUTING_LAYER) metal10
set ::env(MIN_ROUTING_LAYER) metal2
set ::env(MIN_CLK_ROUTING_LAYER) metal4
source $::env(ECO_PDK)/setRC.tcl
source $::env(ECO_PDK)/fastroute.tcl
set block [ord::get_db_block]
proc pins {net} {
    set names {}
    foreach p [$net getITerms] {
        lappend names "[[$p getInst] getName]/[[$p getMTerm] getName]"
    }
    return [lsort $names]
}
proc require {ok msg} { if {!$ok} {error $msg} }
set driver [$block findInst _111032_]
set net [$block findNet _028263_]
set expected [lsort {_111032_/ZN _154854_/B2 _155050_/A2 _155180_/C2 _155193_/A2 _155267_/B1 _155338_/B2 _155482_/A2 place6680/A}]
require [expr {[$block getName] eq "bgm" && [grt::have_routes] &&
    [[$driver getMaster] getName] eq "AOI221_X2" && [pins $net] eq $expected &&
    [llength [$net getBTerms]] == 0}] "Unexpected E002 checkpoint"
set arm $::env(ECO_ARM)
puts "ECO_INPUT $arm [pins $net]"
if {$arm ne "control"} {
    global_route -start_incremental
    if {$arm eq "upsize"} {
        replace_cell _111032_ AOI221_X4
        require [expr {[[$driver getMaster] getName] eq "AOI221_X4" && [pins $net] eq $expected}] "Swap failed"
    } elseif {$arm eq "split"} {
        # Feed the south-west cluster from a buffer near its upstream branch.
        set loads {_155050_/A2 _155193_/A2 _155180_/C2 _155267_/B1}
        insert_buffer -buffer_cell BUF_X2 -load_pins $loads -location {191 43} \
            -buffer_name eco_bgm_buffer -net_name eco_bgm_branch
        set branch [[[$block findInst _155050_] findITerm A2] getNet]
        set rest {}
        foreach p $expected {if {$p ni $loads} {lappend rest $p}}
        set buf ""
        foreach p [$branch getITerms] {
            if {[[$p getMTerm] getIoType] eq "OUTPUT"} {set buf [$p getInst]}
        }
        require [expr {$buf ne "" && [[$buf getMaster] getName] eq "BUF_X2" &&
             [pins $branch] eq [lsort [linsert $loads end "[$buf getName]/Z"]] &&
             [pins $net] eq [lsort [linsert $rest end "[$buf getName]/A"]]}] "Wrong load split"
        puts "ECO_BRANCH [pins $branch]"
    } else {error "Invalid arm"}
    detailed_placement
    global_route -end_incremental
}
check_placement
puts "ECO_READY $arm [[$driver getMaster] getName] [pins $net]"
report_design_area
if {$::env(ECO_PROBE)} {exit}
proc route_once {} {
    detailed_route -output_drc route.drc -output_maze maze.log -or_seed 17 \
        -droute_end_iter 64 -verbose 1 -drc_report_iter_step 5
}
route_once
if {[repair_antennas]} {route_once}
for {set i 1} {$i < 5 && [check_antennas]} {incr i} {
    repair_antennas
    route_once
}
require [design_is_routed] "Incomplete routing"
set ant [check_antennas -report_file antenna.rpt]
report_design_area
filler_placement {FILLCELL_X1 FILLCELL_X2 FILLCELL_X4 FILLCELL_X8 FILLCELL_X16 FILLCELL_X32}
check_placement
global_connect
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $::env(ECO_PDK)/rcx_patterns.rules
write_spef post.spef
read_spef post.spef
report_net -digits 5 _028263_
report_check_types -violators -max_capacitance -max_slew -max_fanout -digits 5
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts "ECO_FINAL $arm [sta::max_capacitance_violation_count] [sta::max_slew_violation_count] [sta::max_fanout_violation_count] $ant [sta::time_sta_ui [sta::worst_slack_cmd max]] [sta::time_sta_ui [sta::worst_slack_cmd min]]"
