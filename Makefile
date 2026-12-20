# RTL simulation — Icarus Verilog
#
#   make test          compile + run every testbench, nonzero exit if any fail
#   make test-<name>   run one testbench (e.g. make test-fsm)
#   make fuzz          cocotb + numpy fuzzing (tb/fuzz/), 1M vectors per FP unit
#                      e.g. make fuzz FUZZ_ARGS="-n 10M --dut fp32_add"
#   make formal        SymbiYosys proofs (formal/)
#   make clean
#
# A testbench passes only if vvp exits cleanly, the log contains a pass line
# ("ALL PASSED" / "ALL TESTS PASSED"), and the log has no nonzero
# "errors: N" count and no "FAIL" line.

IVERILOG ?= iverilog
VVP      ?= vvp
IVFLAGS  := -g2012 -I tb
BUILD    := build
PYTHON   ?= python

CORE := ecc_secded.v fletcher32.v fp16_mul.v acc_round.v mac_cell.v \
        mac_array16.v scratchpad.v fsm.v tensor_core.v

# <name>_RTL (from rtl/) + <name>_TB (from tb/)
fp16_mul_RTL      := fp16_mul.v
fp16_mul_TB       := fp16_mul_tb.v
fp32_add_RTL      := fp32_add.v
fp32_add_TB       := fp32_add_tb.v
acc_round_RTL     := acc_round.v
acc_round_TB      := acc_round_tb.v
mac_cell_RTL      := fp16_mul.v acc_round.v mac_cell.v
mac_cell_TB       := mac_cell_tb.v
mac_array_RTL     := fp16_mul.v acc_round.v mac_cell.v mac_array.v
mac_array_TB      := mac_array_tb.v
mac16_RTL         := fp16_mul.v acc_round.v mac_cell.v mac_array16.v
mac16_TB          := mac_array16_tb.v
scratchpad_RTL    := scratchpad.v
scratchpad_TB     := scratchpad_tb.v
fsm_RTL           := fsm.v
fsm_TB            := fsm_tb.v
fletcher32_RTL    := fletcher32.v
fletcher32_TB     := fletcher32_tb.v
ecc_secded_RTL    := ecc_secded.v
ecc_secded_TB     := ecc_secded_tb.v
tensor_core_RTL   := $(CORE)
tensor_core_TB    := tensor_core_tb.v
double_buffer_RTL := $(CORE)
double_buffer_TB  := tensor_core_double_buffer_tb.v
checksum_RTL      := $(CORE)
checksum_TB       := tensor_core_checksum_tb.v
ecc_int_RTL       := $(CORE)
ecc_int_TB        := tensor_core_ecc_tb.v
multi_tile_RTL    := $(CORE)
multi_tile_TB     := tensor_core_multi_tile_tb.v

TESTS := fp16_mul fp32_add acc_round mac_cell mac_array mac16 scratchpad fsm \
         fletcher32 ecc_secded tensor_core double_buffer checksum ecc_int \
         multi_tile
TEST_TARGETS := $(addprefix test-,$(TESTS))

.PHONY: test fuzz formal clean $(TEST_TARGETS)

# -k: run every testbench even after a failure, still exit nonzero
test:
	@$(MAKE) --no-print-directory -k $(TEST_TARGETS) \
	  || { echo "FAILED: one or more testbenches did not pass"; exit 1; }
	@echo "All $(words $(TESTS)) testbenches passed."

$(TEST_TARGETS): test-%:
	@mkdir -p $(BUILD)/$*
	@if ! $(IVERILOG) $(IVFLAGS) -o $(BUILD)/$*/sim \
	        $(addprefix rtl/,$($*_RTL)) $(addprefix tb/,$($*_TB)) \
	        > $(BUILD)/$*/compile.log 2>&1; then \
	    echo "FAIL  $* (compile)"; cat $(BUILD)/$*/compile.log; exit 1; \
	fi
	@cd $(BUILD)/$* && if $(VVP) -n sim > sim.log 2>&1 \
	        && grep -Eq 'ALL (TESTS )?PASSED' sim.log \
	        && ! grep -Eq 'errors:[[:space:]]*[1-9]' sim.log \
	        && ! grep -q 'FAIL' sim.log; then \
	    echo "PASS  $*"; \
	else \
	    echo "FAIL  $*"; tail -n 30 sim.log; exit 1; \
	fi

# separate from `test`: takes minutes, and needs cocotb + numpy
fuzz:
	$(PYTHON) tb/fuzz/run_fuzz.py $(FUZZ_ARGS)

# needs yowasp-yosys + z3-solver (formal/requirements.txt)
formal:
	$(PYTHON) formal/run_formal.py

clean:
	rm -rf $(BUILD)
