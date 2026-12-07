# HLS wrapper -- build and test without Vitis.
#
#   make            build and run both airframes at the shipped precisions
#   make fw / mr    one airframe
#   make sweep      the fixed-point precision sweep
#   make core       core weight-width sweep
#   make diag       activation tie-flip diagnostic (why max != p99)
#
# Everything here uses fixed_sim.h, a gcc stand-in for ap_fixed. Under Vitis,
# add -DUSE_AP_FIXED and the same sources become the C-sim / cosim testbench.
#
# NOTE ON PORTABILITY: binaries are built in this directory and the golden
# vector file is passed by path, rather than building into /tmp and cd-ing into
# the export folder. The old form needed a Unix /tmp and so could not run under
# Windows make at all. Nothing here needs a shell beyond what `make` provides.
#
# No make on Windows? You do not need one -- Vitis runs this same testbench as
# its C simulation step. To run it by hand:
#   g++ -O2 -I. -I../export_fw -o tb_fw.exe tb_traj_net_hls.cpp traj_net_hls.cpp
#   .\tb_fw.exe ..\export_fw\golden_io.txt

CXX      ?= g++
# the labels are HLS loop names; the pragmas are directives gcc has no use for
CXXFLAGS ?= -O2 -Wall -Wno-unused-label -Wno-unknown-pragmas
SRC       = tb_traj_net_hls.cpp traj_net_hls.cpp
EXPORT_fw = ../export_fw
EXPORT_mr = ../export_mr

.PHONY: all fw mr sweep core diag clean

all: fw mr

define RUN
	@$(CXX) $(CXXFLAGS) -I. -I$(EXPORT_$(1)) $(PREC) -o tb_$(1) $(SRC)
	@./tb_$(1) $(EXPORT_$(1))/golden_io.txt
endef

fw:
	@echo "=== fixed-wing ==="
	$(call RUN,fw)

mr:
	@echo "=== multirotor ==="
	$(call RUN,mr)

# Vary one type at a time; the others stay at the shipped defaults so each
# column isolates a single decision.
sweep:
	@for v in fw mr; do \
	  echo "=== $$v : core port precision (data_t) ==="; \
	  for d in 14 16 18 20 22 24; do \
	    $(CXX) $(CXXFLAGS) -I. -I../export_$$v -DDATA_W=$$d -DDATA_I=8 \
	      -o tb_sweep $(SRC) && \
	    printf "  data<%2d,8> " $$d && \
	    ./tb_sweep ../export_$$v/golden_io.txt | sed -n '2p'; \
	  done; \
	  echo "=== $$v : output precision (out_t) ==="; \
	  for o in 16 18 20 24; do \
	    $(CXX) $(CXXFLAGS) -I. -I../export_$$v -DOUT_W=$$o -DOUT_I=8 \
	      -o tb_sweep $(SRC) && \
	    printf "  out<%2d,8>  " $$o && \
	    ./tb_sweep ../export_$$v/golden_io.txt | sed -n '2p'; \
	  done; \
	  echo "=== $$v : feature interface (feat_t) ==="; \
	  for f in 16 20 24 28 32; do \
	    $(CXX) $(CXXFLAGS) -I. -I../export_$$v -DFEAT_W=$$f -DFEAT_I=12 \
	      -o tb_sweep $(SRC) && \
	    printf "  feat<%2d,12>" $$f && \
	    ./tb_sweep ../export_$$v/golden_io.txt | sed -n '2p'; \
	  done; \
	done

# The default targets test the WRAPPER, with the core in double so its error is
# attributable. This one puts the core in fixed point too and sweeps it. Note
# it reports error against golden_io.txt, whose reference HAS the training-time
# activation quantiser -- so with CORE_AQ=0 (the shipped default, and what a
# stock hls4ml core does) a large number here is two different functions being
# compared, not a precision loss.
core:
	@for v in fw mr; do \
	  echo "=== $$v : core weight width, aq on (comparable to golden) ==="; \
	  for w in 10 12 14 16 18; do \
	    $(CXX) $(CXXFLAGS) -I. -I../export_$$v -DCORE_FIXED -DWGT_W=$$w \
	      -DWGT_I=3 -DCACC_W=32 -DCACC_I=12 -DCORE_AQ=1 -o tb_core $(SRC) && \
	    printf "  wgt<%2d,3> " $$w && \
	    ./tb_core ../export_$$v/golden_io.txt | sed -n '2p'; \
	  done; \
	done

diag:
	@for v in fw mr; do \
	  echo "=== $$v ==="; \
	  for d in 16 20 24 28 32; do \
	    $(CXX) $(CXXFLAGS) -I. -I../export_$$v -DDATA_W=$$d -DDATA_I=8 \
	      -o diag_bin diag.cpp && \
	    ./diag_bin ../export_$$v/golden_io.txt | sed -n '1,4p'; \
	  done; \
	done

clean:
	@rm -f tb_fw tb_mr tb_sweep tb_core diag_bin \
	       tb_fw.exe tb_mr.exe tb_sweep.exe tb_core.exe diag_bin.exe
