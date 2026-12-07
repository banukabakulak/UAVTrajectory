// tb_power.sv -- drive the routed accelerator with the real golden vectors so
// that `report_power` has measured switching activity instead of an assumed
// toggle rate.  Copy into src/hls/ next to run_power.tcl.
//
// The expected outputs are the BOARD's coefficients, not the SOCP reference:
// the RTL and the silicon are the same fixed-point function and must agree bit
// for bit, while both differ from the float reference by the quantisation error
// the paper reports.  So a mismatch here means the simulation is driving the
// design wrongly -- wrong vector order, wrong scaling, wrong memory timing --
// and the power number that follows would be measured on nonsense.
//
// Interface (from traj_net_hls_csynth.rpt, bare build, ap_ctrl_hs):
//   feats      ap_memory  10 (mr) / 11 (fw) words of 32 bits
//   delta_hat  ap_memory   3 words of 32 bits
//   kappa_a    ap_none     1 scalar, 32 bits
//   c_out      ap_memory  12 words of 24 bits, TWO write ports
//   feas       ap_vld     24 bits (present on both airframes; meaningless on mr)

`timescale 1ns / 1ps

module tb_power;

    // N_VEC, N_IN, the four .mem paths and CHECK, written by
    // docs/make_power_vectors.py. Absolute paths, because xsim runs in
    // <project>.sim/sim_1/behav/xsim/ and not here.
    `include "pwr_cfg.vh"

    localparam int  N_OUT = 12;
    localparam real TCLK  = 10.0;          // ns, the 100 MHz the design is timed at

    reg  ap_clk = 1'b0;
    reg  ap_rst = 1'b1;                    // bare build: active HIGH
    reg  ap_start = 1'b0;
    wire ap_done, ap_idle, ap_ready;

    wire [3:0]  feats_address0;
    wire        feats_ce0;
    reg  [31:0] feats_q0;

    wire [1:0]  delta_hat_address0;
    wire        delta_hat_ce0;
    reg  [31:0] delta_hat_q0;

    reg  [31:0] kappa_a;

    wire [3:0]  c_out_address0, c_out_address1;
    wire        c_out_ce0, c_out_we0, c_out_ce1, c_out_we1;
    wire [23:0] c_out_d0, c_out_d1;

    wire [23:0] feas;
    wire        feas_ap_vld;

    reg [31:0] FEAT [0:N_VEC*N_IN-1];
    reg [31:0] DELT [0:N_VEC*3-1];
    reg [31:0] KAPP [0:N_VEC-1];
    reg [23:0] GLD  [0:N_VEC*N_OUT-1];
    reg [23:0] COUT [0:N_OUT-1];

    integer vbase_f, vbase_d;
    integer v, i, errors, checked;
    integer t_start, t_end, cyc_min, cyc_max;

    always #(TCLK/2.0) ap_clk = ~ap_clk;

    // ---- the two input memories, one cycle of read latency, as ap_memory expects
    always @(posedge ap_clk) begin
        if (feats_ce0)     feats_q0     <= FEAT[vbase_f + feats_address0];
        if (delta_hat_ce0) delta_hat_q0 <= DELT[vbase_d + delta_hat_address0];
    end

    // ---- the output memory, two write ports
    always @(posedge ap_clk) begin
        if (c_out_ce0 && c_out_we0) COUT[c_out_address0] <= c_out_d0;
        if (c_out_ce1 && c_out_we1) COUT[c_out_address1] <= c_out_d1;
    end

    traj_net_hls dut (
        .ap_clk             (ap_clk),
        .ap_rst             (ap_rst),
        .ap_start           (ap_start),
        .ap_done            (ap_done),
        .ap_idle            (ap_idle),
        .ap_ready           (ap_ready),
        .feats_address0     (feats_address0),
        .feats_ce0          (feats_ce0),
        .feats_q0           (feats_q0),
        .delta_hat_address0 (delta_hat_address0),
        .delta_hat_ce0      (delta_hat_ce0),
        .delta_hat_q0       (delta_hat_q0),
        .kappa_a            (kappa_a),
        .c_out_address0     (c_out_address0),
        .c_out_ce0          (c_out_ce0),
        .c_out_we0          (c_out_we0),
        .c_out_d0           (c_out_d0),
        .c_out_address1     (c_out_address1),
        .c_out_ce1          (c_out_ce1),
        .c_out_we1          (c_out_we1),
        .c_out_d1           (c_out_d1),
        .feas               (feas),
        .feas_ap_vld        (feas_ap_vld)
    );

    task automatic plan_one(input integer vec);
        integer cyc;
        begin
            vbase_f = vec * N_IN;
            vbase_d = vec * 3;
            kappa_a = KAPP[vec];
            @(posedge ap_clk);
            ap_start <= 1'b1;
            @(posedge ap_clk);
            ap_start <= 1'b0;
            cyc = 0;
            while (!ap_done) begin
                @(posedge ap_clk);
                cyc = cyc + 1;
            end
            if (cyc < cyc_min) cyc_min = cyc;
            if (cyc > cyc_max) cyc_max = cyc;
        end
    endtask

    initial begin
        $readmemh(FEATS, FEAT);
        $readmemh(DELTA, DELT);
        $readmemh(KAPPA, KAPP);
        if (CHECK) $readmemh(GOLD, GLD);

        errors  = 0;
        checked = 0;
        cyc_min = 1 << 30;
        cyc_max = 0;

        repeat (16) @(posedge ap_clk);
        ap_rst = 1'b0;
        repeat (4) @(posedge ap_clk);

        for (v = 0; v < N_VEC; v = v + 1) begin
            plan_one(v);
            repeat (3) @(posedge ap_clk);   // let the final c_out write land
            if (CHECK) begin
                for (i = 0; i < N_OUT; i = i + 1) begin
                    checked = checked + 1;
                    if (COUT[i] !== GLD[v*N_OUT + i]) begin
                        errors = errors + 1;
                        if (errors <= 10)
                            $display("MISMATCH vector %0d coefficient %0d: RTL %h, board %h",
                                     v, i, COUT[i], GLD[v*N_OUT + i]);
                    end
                end
            end
        end

        $display("");
        $display("================================================================");
        $display("  tb_power: %0d vectors, %0d inputs each", N_VEC, N_IN);
        $display("  latency  min %0d  max %0d cycles   (gap %0d)",
                 cyc_min, cyc_max, cyc_max - cyc_min);
        if (CHECK) begin
            if (errors == 0)
                $display("  PASS  all %0d coefficients identical to the board", checked);
            else begin
                $display("  FAIL  %0d of %0d coefficients differ from the board.", errors, checked);
                $display("        The power number below would be measured on wrong activity.");
            end
        end else begin
            $display("  (no board capture supplied; drove only, did not check)");
        end
        $display("================================================================");
        $display("");
        $finish;
    end

endmodule
