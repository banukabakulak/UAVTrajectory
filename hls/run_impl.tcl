# run_impl.tcl -- Vivado out-of-context implementation of the HLS output.
#
# Turns the SYNTHESIS ESTIMATES in traj_net_hls_csynth.rpt into POST-ROUTE
# MEASUREMENTS: real LUT/FF/DSP/BRAM after placement and routing, and real
# timing slack against the 100 MHz target.
#
#   vivado -mode batch -source run_impl.tcl -tclargs fw
#   vivado -mode batch -source run_impl.tcl -tclargs mr
#
# Run from hls/, AFTER run_hls.tcl has produced the RTL. Results land in
#   impl_<veh>/utilization_route.rpt      <- the numbers for the paper
#   impl_<veh>/timing_route.rpt
# and a summary is printed at the end.
#
# ---------------------------------------------------------------------------
# WHY THIS USES A REAL PROJECT AND NOT AN IN-MEMORY ONE
#
# The first version of this script read the .v files into an in-memory project
# and called synth_design. That fails, and the failure is worth recording
# because all three of its causes are invisible until you try:
#
#   1. HLS does not emit every module as RTL. Anything backed by a packaged
#      Xilinx core -- here the float-to-fixed converter on the weight ROM
#      reads, `fpext_32ns_64_2_no_dsp_1` -- arrives as a REFERENCE plus a
#      generator script (*.tcl) sitting next to the Verilog. Read only the .v
#      and synthesis stops with "module ..._ip not found".
#
#   2. The weight ROMs are initialised with $readmemh from RELATIVE paths.
#      Vivado resolves those against the synthesis run directory, not against
#      the source directory, so the ROMs come up empty -- which synthesises,
#      routes, and is silently wrong. Adding the .dat files to the project is
#      what makes Vivado find them.
#
#   3. Generating IP needs a project on disk. create_ip has nowhere to put its
#      output in an in-memory project.
#
# The project exists to solve 1 and 3 -- it gives create_ip somewhere to write,
# and it makes Vivado track the data files. Synthesis and implementation are
# then driven directly with synth_design / place_design / route_design rather
# than through launch_runs, because the run infrastructure adds nothing here
# and its out-of-context switch is not a settable run property in 2024.1
# (STEPS.SYNTH_DESIGN.ARGS.MODE does not exist).
# ---------------------------------------------------------------------------
#
# WHY OUT OF CONTEXT: no I/O buffers are inserted on the ports. This is an IP
# block that will sit inside a larger system, not a chip with its own pins, and
# the xc7z010 does not have enough pins for 32-bit data ports anyway.
#
# NO POWER REPORT, DELIBERATELY. Without switching activity from a simulation
# any figure Vivado gives is a vectorless estimate on default toggle rates.
# That is not measured power. An honest number needs a block design and a SAIF.

set veh ""
foreach a $argv {
    switch -- $a {
        fw { set veh "fw" }
        mr { set veh "mr" }
    }
}
if {$veh eq ""} {
    puts "usage: vivado -mode batch -source run_impl.tcl -tclargs fw|mr"
    exit 1
}

set here [file normalize [file dirname [info script]]]
set rtl  [file normalize $here/traj_net_hls_$veh/sol1/syn/verilog]
set out  [file normalize $here/impl_$veh]

if {![file isdirectory $rtl]} {
    puts "ERROR: $rtl not found."
    puts "       Run first:  vitis_hls -f run_hls.tcl $veh"
    exit 1
}
file delete -force $out
file mkdir $out

# $readmemh in the ROMs uses relative paths. The .dat files are added to the
# project below, which is the supported fix, but running from the RTL directory
# as well costs nothing and covers the case where Vivado resolves them against
# the current directory instead.
cd $rtl

create_project -force impl_$veh [file join $out prj] -part xc7z010clg400-1
set_property target_language Verilog [current_project]

# ---- RTL -------------------------------------------------------------------
set vfiles [glob -nocomplain $rtl/*.v]
if {[llength $vfiles] == 0} { puts "ERROR: no Verilog in $rtl"; exit 1 }
add_files -norecurse $vfiles
set svfiles [glob -nocomplain $rtl/*.sv]
if {[llength $svfiles] > 0} { add_files -norecurse $svfiles }

# ---- ROM contents ----------------------------------------------------------
# See note 2 above. Without these the design synthesises with empty weights.
set datfiles [glob -nocomplain $rtl/*.dat]
if {[llength $datfiles] > 0} {
    add_files -norecurse $datfiles
    puts "added [llength $datfiles] ROM data files"
} else {
    puts "WARNING: no .dat files found -- if the RTL uses \$readmemh, the"
    puts "         weight ROMs will be EMPTY and every number below is wrong."
}

# ---- IP cores HLS references but does not emit ------------------------------
set iptcl [glob -nocomplain $rtl/*.tcl]
foreach t $iptcl {
    puts "generating IP from [file tail $t]"
    if {[catch {source $t} err]} {
        puts "  note: [file tail $t] did not run cleanly: $err"
    }
}
if {[llength [get_ips]] > 0} {
    puts "generating targets for [llength [get_ips]] IP core(s)"
    generate_target all [get_ips]
    catch {synth_ip [get_ips]}
}

# ---- constraints -----------------------------------------------------------
set xdc [file join $out ap_clk.xdc]
set fh [open $xdc w]
puts $fh "create_clock -period 10.000 -name ap_clk \[get_ports ap_clk\]"
close $fh
add_files -fileset constrs_1 -norecurse $xdc

set_property top traj_net_hls [current_fileset]
update_compile_order -fileset sources_1

# ---- synthesis + implementation --------------------------------------------
puts "\n=== synthesis ==="
synth_design -top traj_net_hls -part xc7z010clg400-1 -mode out_of_context
report_utilization -file [file join $out utilization_synth.rpt]

puts "\n=== implementation ==="
opt_design
place_design
phys_opt_design
route_design

report_utilization -file [file join $out utilization_route.rpt]
report_utilization -hierarchical -file [file join $out utilization_hier.rpt]
report_timing_summary -delay_type min_max -max_paths 10 \
    -file [file join $out timing_route.rpt]

# ---- concise summary --------------------------------------------------------
set u [report_utilization -return_string]
proc row {txt name} {
    foreach line [split $txt "\n"] {
        if {[regexp "^\\|\\s+$name\\s+\\|" $line]} {
            set f [split $line "|"]
            return [list [string trim [lindex $f 2]] \
                         [string trim [lindex $f 5]] \
                         [string trim [lindex $f 6]]]
        }
    }
    return {}
}

set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set whs [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]

puts "\n================================================================"
puts "  POST-ROUTE  --  traj_net_hls  ($veh)  on xc7z010clg400-1"
puts "================================================================"
foreach n {"Slice LUTs" "Slice Registers" "Block RAM Tile" "DSPs"} {
    set r [row $u $n]
    if {[llength $r] == 3} {
        puts [format "  %-18s %8s / %-8s %6s %%" \
              $n [lindex $r 0] [lindex $r 1] [lindex $r 2]]
    }
}
puts ""
puts [format "  worst setup slack   %s ns   (target period 10.000 ns)" $wns]
puts [format "  worst hold slack    %s ns" $whs]
if {$wns >= 0} {
    puts [format "  achieved period     %.3f ns  ->  %.1f MHz" \
          [expr {10.0 - $wns}] [expr {1000.0 / (10.0 - $wns)}]]
    puts "  TIMING MET at 100 MHz"
} else {
    puts "  TIMING NOT MET at 100 MHz -- see timing_route.rpt"
}
puts ""
puts "  NOTE: Vivado counts Block RAM in TILES (36 Kbit); the xc7z010 has 60."
puts "  Vitis HLS counts BRAM_18K and reports 120 available. The same memory"
puts "  shows about half the count here. Compare percentages, not counts."
puts ""
puts "  reports: [file nativename $out]"
puts "================================================================\n"
exit 0
