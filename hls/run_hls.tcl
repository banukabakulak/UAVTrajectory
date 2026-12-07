# run_hls.tcl -- synthesise the trajectory planner for the Zybo Z7-10.
#
#   vitis_hls -f run_hls.tcl                 # fixed-wing, csim + csynth
#   vitis_hls -f run_hls.tcl fw              # same
#   vitis_hls -f run_hls.tcl mr              # multirotor
#   vitis_hls -f run_hls.tcl fw cosim        # + RTL co-simulation (32 vectors)
#   vitis_hls -f run_hls.tcl fw axi export    # AXI4-Lite block, exported as IP
#
# Run it from src/hls/. Reports land in
#   traj_net_hls_<veh>[_axi]/sol1/syn/report/traj_net_hls_csynth.rpt
# and the numbers the paper needs are in its Timing and Utilization sections.
#
# `axi` puts every port in AXI4-Lite registers (see the AXI_IF block in
# traj_net_hls.cpp) so the Zynq processor can drive it: 15 words in, 13 out,
# no DMA. It builds into its OWN project directory, so the bare build the
# paper's out-of-context numbers come from is never overwritten -- the two
# are different designs and must be reported separately.

set veh "fw"
set do_cosim 0
set do_export 0
set do_axi 0
foreach arg $argv {
    switch -- $arg {
        fw     { set veh "fw" }
        mr     { set veh "mr" }
        cosim  { set do_cosim 1 }
        export { set do_export 1 }
        axi    { set do_axi 1 }
    }
}
set tag $veh
if {$do_axi} { set tag "${veh}_axi" }

set here   [file normalize [file dirname [info script]]]
set expdir [file normalize $here/../export_$veh]
if {![file exists $expdir/traj_net.h]} {
    puts "ERROR: $expdir/traj_net.h not found."
    puts "       Run:  python -m uavtraj.export --ckpt runs/${veh}_final.pt --test data/${veh}_test.npz --outdir export_$veh"
    exit 1
}

# -DUSE_AP_FIXED  : real ap_fixed instead of the gcc stand-in in fixed_sim.h
# -DCORE_FIXED    : synthesise the fixed-point MLP core too, so the numbers
#                   cover the WHOLE chain and not just the structural layers.
#                   Drop it and link the hls4ml core instead once that project
#                   is built.
set cflags "-I$here -I$expdir -DUSE_AP_FIXED -DCORE_FIXED -std=c++14"
if {$do_axi} { append cflags " -DAXI_IF" }

open_project -reset traj_net_hls_$tag
set_top traj_net_hls
add_files $here/traj_net_hls.cpp -cflags $cflags
add_files -tb $here/tb_traj_net_hls.cpp -cflags $cflags
add_files -tb $expdir/golden_io.txt

open_solution -reset "sol1" -flow_target vivado
set_part {xc7z010clg400-1}
create_clock -period 10 -name default    ;# 100 MHz

# The C testbench is the same one `make` runs, so csim is a real regression:
# it returns non-zero if the terminal residual is not exactly zero or the p99
# coefficient error exceeds 1% of a coefficient standard deviation, and
# csim_design fails the run when it does.
csim_design -argv "golden_io.txt"

csynth_design

if {$do_cosim} {
    # RTL co-simulation. Worth doing once before believing the latency number:
    # csynth reports the schedule it INTENDS, cosim reports what the RTL took.
    #
    # It runs an event simulator over every cycle of every vector, so the full
    # 256 are 2.3 M cycles (fw) and 6.5 M (mr). The latency is the same on
    # vector 32 as on vector 256, and csim has already run the accuracy gates
    # over all 256, so the testbench is told to stop after COSIM_VECTORS.
    # Set it to 256 to co-simulate the whole set.
    if {![info exists env(COSIM_VECTORS)]} { set nvec 32 } \
    else { set nvec $env(COSIM_VECTORS) }
    puts "cosim: $nvec vectors (latency measurement; accuracy is csim's job)"
    cosim_design -trace_level none -argv "golden_io.txt $nvec"
}
if {$do_export} {
    export_design -format ip_catalog -rtl verilog \
        -display_name "UAV quintic trajectory planner ($veh)" \
        -description "Energy-optimal quintic coefficients, exact terminal\
 constraint, fixed point" -vendor "uav" -library "planner" -version "1.0"
}

puts ""
puts "report: [file normalize traj_net_hls_$tag/sol1/syn/report/traj_net_hls_csynth.rpt]"
if {$do_export} {
    puts "IP:     [file normalize traj_net_hls_$tag/sol1/impl/ip]"
}
exit 0
