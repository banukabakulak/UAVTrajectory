# run_power.tcl -- measured PL power for the accelerator, replacing the
# vectorless estimate.
#
#   python make_power_vectors.py mr --capture capture_mr_256_run4.txt
#   cd hls
#   vivado -mode batch -source run_power.tcl -tclargs mr
#
# Writes:
#   pwr_<veh>/power_saif.rpt      <- the number for the paper
#   pwr_<veh>/power_vectorless.rpt   the old assumption, for the comparison
#   pwr_<veh>/tb_power.log           the testbench's PASS/FAIL line
#   pwr_<veh>/routed.dcp             so this need never be re-run
#
# WHY A BEHAVIOURAL SIMULATION. The SAIF is logged from the HLS RTL, not from
# the routed netlist, and Vivado maps it onto the implemented design by
# hierarchical name. Synthesis renames and merges, so the match is partial --
# report_power prints the percentage it matched, and THAT NUMBER MUST BE
# QUOTED ALONGSIDE THE WATTS. A SAIF covering most of the sequential elements
# is a real measurement of the design's activity on its own workload; one that
# matched a handful of nets is the vectorless estimate wearing a disguise.
# The alternative, a post-implementation timing simulation, matches exactly but
# needs an SDF-annotated netlist and runs far longer; if the match rate below
# disappoints, that is the escalation.

set veh ""
foreach a $argv {
    switch -- $a {
        fw { set veh "fw" }
        mr { set veh "mr" }
    }
}
if {$veh eq ""} {
    puts "usage: vivado -mode batch -source run_power.tcl -tclargs fw|mr"
    exit 1
}

set here [file normalize [file dirname [info script]]]
set rtl  [file normalize $here/traj_net_hls_$veh/sol1/syn/verilog]
set out  [file normalize $here/pwr_$veh]

if {![file isdirectory $rtl]} {
    puts "ERROR: $rtl not found.  Run first:  vitis_hls -f run_hls.tcl $veh"
    exit 1
}
foreach f {pwr_cfg.vh tb_power.sv} {
    if {![file exists [file join $here $f]]} {
        puts "ERROR: $f not in [file nativename $here]."
        puts "       Copy tb_power.sv from docs/ and run make_power_vectors.py."
        exit 1
    }
}

file delete -force $out
file mkdir $out

create_project -force pwr_$veh [file join $out prj] -part xc7z010clg400-1
set_property target_language Verilog [current_project]

# ---- design sources: exactly what run_impl.tcl uses
add_files -norecurse [glob -nocomplain $rtl/*.v]
set sv [glob -nocomplain $rtl/*.sv]
if {[llength $sv] > 0} { add_files -norecurse $sv }
# The .dat files hold the trained weights as ROM contents. They depend on the
# EXPORT, not on the interface, so the AXI build's copies are byte-identical to
# the bare build's and either set is correct here. That matters because the
# bare build's copies have been observed to disappear after an implementation
# run, while the AXI build's survived -- so look in both, and work from COPIES
# so that this script can never be the thing that consumes them.
set datdir [file join $out dat]
file mkdir $datdir
set dat {}
foreach cand [list $rtl [file normalize $here/traj_net_hls_${veh}_axi/sol1/syn/verilog]] {
    set found [glob -nocomplain $cand/*.dat]
    if {[llength $found] > 0} {
        puts "ROM data: [llength $found] files from [file nativename $cand]"
        foreach f $found { file copy -force $f $datdir }
        set dat [glob -nocomplain $datdir/*.dat]
        break
    }
    puts "ROM data: none in [file nativename $cand]"
}
if {[llength $dat] > 0} {
    add_files -norecurse $dat
    puts "added [llength $dat] ROM data files (copies, originals untouched)"
} else {
    puts "ERROR: no .dat files in either the bare or the AXI build."
    puts "       Without them the weight ROMs synthesise EMPTY: the checker"
    puts "       would fail and the power number would describe a circuit that"
    puts "       computes nothing. Regenerate the RTL:"
    puts ""
    puts "           vitis_hls -f run_hls.tcl $veh"
    puts ""
    puts "       then run this script again."
    exit 1
}
foreach t [glob -nocomplain $rtl/*.tcl] {
    puts "generating IP from [file tail $t]"
    if {[catch {source $t} err]} { puts "  note: [file tail $t]: $err" }
}
if {[llength [get_ips]] > 0} {
    generate_target all [get_ips]
    catch {synth_ip [get_ips]}
}

set xdc [file join $out ap_clk.xdc]
set fh [open $xdc w]
puts $fh "create_clock -period 10.000 -name ap_clk \[get_ports ap_clk\]"
close $fh
add_files -fileset constrs_1 -norecurse $xdc
set_property top traj_net_hls [current_fileset]

# ---- simulation source
add_files -fileset sim_1 -norecurse [file join $here tb_power.sv]
set_property file_type SystemVerilog [get_files [file join $here tb_power.sv]]
set_property include_dirs $here [get_filesets sim_1]
set_property top tb_power [get_filesets sim_1]
# 0ns, NOT all: launch_simulation must load the design and STOP at time 0 so
# that the SAIF is opened before anything runs. With {all} the testbench runs
# to $finish during launch_simulation and the later "run all" has no events
# left, producing an empty SAIF and a power report that is silently vectorless.
set_property -name {xsim.simulate.runtime} -value {0ns} -objects [get_filesets sim_1]
update_compile_order -fileset sources_1

# ---- behavioural simulation, logging switching activity
puts "\n=== simulation (logging SAIF) ==="
set saif [file join $out activity.saif]
launch_simulation -mode behavioral
open_saif $saif
# log_saif needs OBJECTS, not a scope -- the scope form errors with
# "No matching object to log found". Enumerating the subtree is slow, so keep
# the vector count small (see make_power_vectors.py --vectors).
set objs [get_objects -r /tb_power/dut/*]
puts "logging [llength $objs] objects for switching activity"
log_saif $objs
run all
close_saif
set simlog [current_sim]
close_sim

if {![file exists $saif]} {
    puts "ERROR: no SAIF written.  The simulation did not reach close_saif;"
    puts "       look at [file nativename $out]/prj/pwr_$veh.sim for the log."
    exit 1
}
puts "SAIF: [file nativename $saif] ([file size $saif] bytes)"

# ---- implement, out of context, exactly as run_impl.tcl does
puts "\n=== synthesis and implementation ==="
synth_design -top traj_net_hls -part xc7z010clg400-1 -mode out_of_context
opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force [file join $out routed.dcp]

# ---- the two power numbers, side by side
report_power -file [file join $out power_vectorless.rpt]
set vect [report_power -return_string]

read_saif -strip_path tb_power/dut $saif
report_power -file [file join $out power_saif.rpt]
set meas [report_power -return_string]

proc grab {txt pat} {
    foreach line [split $txt "\n"] {
        if {[regexp $pat $line -> v]} { return [string trim $v] }
    }
    return "?"
}

puts "\n================================================================"
puts "  POWER  --  traj_net_hls ($veh), xc7z010clg400-1, 100 MHz"
puts "================================================================"
puts [format "  dynamic, vectorless      %s W" \
      [grab $vect {Dynamic \(W\)\s*\|\s*([0-9.]+)}]]
puts [format "  dynamic, measured SAIF   %s W" \
      [grab $meas {Dynamic \(W\)\s*\|\s*([0-9.]+)}]]
puts [format "  total on-chip, SAIF      %s W" \
      [grab $meas {Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)}]]
puts ""
puts "  QUOTE THE MATCH RATE WITH THE WATTAGE. Look in"
puts "  [file nativename [file join $out power_saif.rpt]] for the"
puts "  'Confidence level' and the vectorless/simulated signal split. A high"
puts "  vectorless fraction means the SAIF did not reach the logic and the"
puts "  number is not the measurement it looks like."
puts "================================================================\n"
exit 0
