/* board_stream.c -- the board as a planner on the serial port (used in the demo
 * video and by host/fpga_link.py).
 *
 *   host -> "?\n"                      board -> "READY n_in n_out has_feas ticks_per_s base"
 *   host -> "P f0 .. f{n-1} d0 d1 d2 k\n"   raw Q11.20 integers
 *   board -> "C seq ticks feas c0 .. c11"   raw Q7.16 integers, ticks = start-to-done
 *   host -> "Q\n"                      ends the session (the board keeps listening)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xparameters.h"
#include "xtime_l.h"
#include "xil_printf.h"
#include "inbyte.h"
#include "xtraj_net_hls.h"

#define OUT_BITS 24
#ifndef N_IN
#define N_IN XTRAJ_NET_HLS_CTRL_DEPTH_FEATS
#endif
#ifndef HAS_FEAS
#define HAS_FEAS (N_IN == 11)
#endif

static int32_t sext24(u32 w) { return ((int32_t)(w << (32 - OUT_BITS))) >> (32 - OUT_BITS); }

static int read_line(char *buf, int cap) {
    int n = 0;
    for (;;) {
        char ch = inbyte();
        if (ch == '\r') continue;
        if (ch == '\n') { buf[n] = 0; return n; }
        if (n < cap - 1) buf[n++] = ch;
    }
}

int main(void) {
    static char line[1024];
    XTraj_net_hls ip;
    XTraj_net_hls_Initialize(&ip, XPAR_TRAJ_NET_HLS_0_BASEADDR);
    u32 seq = 0;
    for (;;) {
        read_line(line, sizeof line);
        if (line[0] == '?') {
            xil_printf("READY %d 12 %d %d %08x\r\n", N_IN, HAS_FEAS, (int)COUNTS_PER_SECOND,
                       (unsigned)XPAR_TRAJ_NET_HLS_0_BASEADDR);
        } else if (line[0] == 'P') {
            int32_t v[N_IN + 4];
            char *p = line + 1, *e;
            int k = 0;
            for (; k < N_IN + 4; k++) {
                long x = strtol(p, &e, 10);
                if (e == p) break;
                v[k] = (int32_t)x; p = e;
            }
            if (k != N_IN + 4) { xil_printf("E %u expected %d values, got %d\r\n", seq, N_IN + 4, k); continue; }
            XTraj_net_hls_Write_feats_Words(&ip, 0, (word_type *)v, N_IN);
            XTraj_net_hls_Write_delta_hat_Words(&ip, 0, (word_type *)(v + N_IN), 3);
            XTraj_net_hls_Set_kappa_a(&ip, (u32)v[N_IN + 3]);
            XTime t0, t1;
            XTime_GetTime(&t0);
            XTraj_net_hls_Start(&ip);
            while (!XTraj_net_hls_IsDone(&ip)) { }
            XTime_GetTime(&t1);
            u32 c[12];
            XTraj_net_hls_Read_c_out_Words(&ip, 0, (word_type *)c, 12);
            int32_t feas = HAS_FEAS ? sext24(XTraj_net_hls_Get_feas(&ip)) : 0;
            xil_printf("C %u %u %d", seq++, (unsigned)(t1 - t0), (int)feas);
            for (int i = 0; i < 12; i++) xil_printf(" %d", (int)sext24(c[i]));
            xil_printf("\r\n");
        } else if (line[0] == 'Q') {
            xil_printf("BYE\r\n");
        }
    }
    return 0;
}
