# Recheck the measured driver and all sinks on each restored GRT database.
proc driver_state {name pin} {
    global block
    set inst [$block findInst $name]
    set term [$inst findITerm $pin]
    set net [$term getNet]
    require [expr {[[$term getMTerm] getIoType] eq "OUTPUT" &&
                   [$net getSigType] eq "SIGNAL" && ![llength [$net getBTerms]]}] "Not an internal signal"
    set sinks {}
    foreach t [$net getITerms] {
        if {[[$t getMTerm] getIoType] eq "INPUT"} {
            lappend sinks "[[$t getInst] getName]/[[$t getMTerm] getName]"
        }
    }
    require [expr {[llength $sinks]+1==[llength [$net getITerms]] && [llength $sinks]>0}] "Bad fanout"
    return [list [[$inst getMaster] getName] [$net getName] [lsort $sinks]]
}

proc snapshot_drivers {} {
    report_check_types -max_capacitance -violators -no_line_splits -digits 6 > caps.rpt
    set file [open caps.rpt r]
    set saved [open drivers.txt w]
    set found 0
    while {[gets $file line]>=0} {
        if {[regexp {^\s*(\S+)/(\w+)\s+(\S+)\s+(\S+)\s+\S+\s+\(VIOLATED\)} $line -> inst pin limit load]} {
            lassign [driver_state $inst $pin] master net sinks
            puts $saved [list $inst $pin $master $load $net $sinks]
            incr found
        }
    }
    close $file
    close $saved
    require [expr {$found==[sta::max_capacitance_violation_count]}] "Cap inventory mismatch"
}

proc split_net {inst pin net sinks buf} {
    global block
    set dbu [$block getDbUnitsPerMicron]
    lassign [[$block findInst $inst] getLocation] x y
    set distances {}
    foreach t [$net getITerms] {
        if {[[$t getMTerm] getIoType] ne "INPUT"} {continue}
        set cell [$t getInst]
        lassign [$cell getLocation] tx ty
        lappend distances [list [expr {abs($tx-$x)+abs($ty-$y)}] "[$cell getName]/[[$t getMTerm] getName]" $tx $ty]
    }
    set loads {}
    set cx 0
    set cy 0
    foreach item [lrange [lsort -integer -decreasing -index 0 $distances] 0 [expr {([llength $sinks]-1)/2}]] {
        lassign $item dist id tx ty
        lappend loads $id
        incr cx $tx
        incr cy $ty
    }
    set n [llength $loads]
    set loc [list [expr {(double($cx)/$n+$x)/(2*$dbu)}] [expr {(double($cy)/$n+$y)/(2*$dbu)}]]
    insert_buffer -buffer_cell $buf -load_pins $loads -location $loc -buffer_name cr2g_buf -net_name cr2g_net
    set rest [list "$inst/$pin"]
    foreach s $sinks {if {$s ni $loads} {lappend rest $s}}
    set added {}
    foreach p [pins $net] {if {$p ni $rest} {lappend added $p}}
    require [expr {[llength $added]==1 && [regexp {^(.+)/A$} [lindex $added 0] -> bufname]}] "Missing new input"
    set b [$block findInst $bufname]
    set branch [[$b findITerm Z] getNet]
    require [expr {[[$b getMaster] getName] eq $buf &&
                   [pins $net] eq [lsort [concat $rest $added]] &&
                   [pins $branch] eq [lsort [linsert $loads end "$bufname/Z"]]}] "Load split mismatch"
    puts "SPLIT $bufname $loc $loads"
}

set arm $::env(ECO_ARM)
require [expr {[grt::have_routes] && [$block getName] eq $::env(ECO_TOP)}] "Wrong parent"
if {$arm ne "control"} {
    global_route -start_incremental
    set fh [open drivers.txt r]
    set edits 0
    while {[gets $fh row]>=0} {
        lassign $row name pin master load netname sinks
        require [expr {[driver_state $name $pin] eq [list $master $netname $sinks]}] "Driver changed"
        set net [$block findNet $netname]
        set target [dict get $::env(ECO_MAP) $master]
        if {$arm eq "upsize"} {
            replace_cell $name $target
            require [expr {[driver_state $name $pin] eq [list $target $netname $sinks]}] "Illegal swap"
        } elseif {$arm eq "split"} {
            split_net $name $pin $net $sinks $target
        } else {error "Unknown edit"}
        puts "EDIT $name $pin $master $target"
        incr edits
    }
    close $fh
    require [expr {$edits==$::env(ECO_COUNT)}] "Missing ECO"
    detailed_placement
    global_route -end_incremental
}
check_placement
puts "ECO_READY $arm [$block getName]"
report_design_area
if {$::env(ECO_PROBE)} {exit}
