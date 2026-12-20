# Keep the standard platform PDN and enlarge only floorplans too small for it.
set stage3_min_side $::env(STAGE3_MIN_CORE_SIDE_UM)
if {$stage3_min_side > 0} {
  set stage3_block [ord::get_db_block]
  set stage3_dbu [$stage3_block getDbUnitsPerMicron]
  set stage3_area 0.0
  foreach stage3_inst [$stage3_block getInsts] {
    set stage3_master [$stage3_inst getMaster]
    set stage3_area [expr {$stage3_area +
      (double([$stage3_master getWidth]) / $stage3_dbu) *
      (double([$stage3_master getHeight]) / $stage3_dbu)}]
  }
  set stage3_target_side [expr {sqrt(100.0 * $stage3_area / $::env(CORE_UTILIZATION))}]
  if {$stage3_target_side < $stage3_min_side} {
    set stage3_margin $::env(CORE_MARGIN)
    set stage3_core_high [expr {$stage3_min_side + $stage3_margin}]
    set stage3_die_high [expr {$stage3_core_high + $stage3_margin}]
    set ::env(CORE_AREA) [list $stage3_margin $stage3_margin $stage3_core_high $stage3_core_high]
    set ::env(DIE_AREA) [list 0 0 $stage3_die_high $stage3_die_high]
    puts "STAGE3_PDN_CORE_FLOOR requested_side_um=$stage3_target_side min_side_um=$stage3_min_side"
    unset ::env(CORE_UTILIZATION)
  }
}
