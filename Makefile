# The default build and tests use a standard C++20 compiler and Python.
FTLC ?= $(if $(wildcard ../ftlc/build/x64-linux/ftlc),../ftlc/build/x64-linux/ftlc,ftlc)
JOBS ?= 2
PYTHON ?= python3
BIN := build/linux
COMMON := -std=c++20 -Iinclude
CXX_COMMON := $(COMMON) -Wall -Wextra -Wpedantic $(CXXFLAGS)
HEADERS := include/ada_turbo/prompt_index.hpp
export OMP_NUM_THREADS := 2

.PHONY: all check check-ftlc check-gcc check-harness check-gpu check-verify check-verify-ftlc
.PHONY: bench bench-compare bench-gpu bench-verify bench-crossover

all: $(BIN)/ada-gcc

$(BIN) results:
	mkdir -p $@

$(BIN)/ada-ftlc: src/replay.cpp $(HEADERS) Makefile $(wildcard $(FTLC)) | $(BIN)
	"$(FTLC)" -j $(JOBS) $(COMMON) -O3 $< -o $@

$(BIN)/ada-gcc: src/replay.cpp $(HEADERS) Makefile | $(BIN)
	$(CXX) $(CXX_COMMON) -O3 $< -o $@

$(BIN)/test-ftlc-%: tests/prompt_index.cpp $(HEADERS) Makefile $(wildcard $(FTLC)) | $(BIN)
	"$(FTLC)" -j $(JOBS) $(COMMON) -O$* $< -o $@

$(BIN)/test-gcc-%: tests/prompt_index.cpp $(HEADERS) Makefile | $(BIN)
	$(CXX) $(CXX_COMMON) -O$* $< -o $@

check: check-gcc

check-harness:
	$(PYTHON) tests/test_benchmarks.py

check-ftlc: $(BIN)/test-ftlc-0 $(BIN)/test-ftlc-3 $(BIN)/ada-ftlc check-harness
	$(BIN)/test-ftlc-0
	$(BIN)/test-ftlc-3
	$(PYTHON) tests/test_cli.py $(BIN)/ada-ftlc

check-gcc: $(BIN)/test-gcc-0 $(BIN)/test-gcc-3 $(BIN)/ada-gcc check-harness
	$(BIN)/test-gcc-0
	$(BIN)/test-gcc-3
	$(PYTHON) tests/test_cli.py $(BIN)/ada-gcc

check-gpu:
	$(PYTHON) tests/test_gpu.py -v

check-verify: $(BIN)/ada-gcc
check-verify-ftlc: $(BIN)/ada-ftlc
check-verify check-verify-ftlc:
	$(PYTHON) tests/test_verification.py $< -v

bench: $(BIN)/ada-gcc
bench-compare: $(BIN)/ada-ftlc $(BIN)/ada-gcc
bench-compare: CPU_REPORT := results/cpu-compare.json
bench: CPU_REPORT := results/cpu.json
bench bench-compare: | results
	$(PYTHON) benchmarks/cpu.py $^ > $(CPU_REPORT).tmp
	mv $(CPU_REPORT).tmp $(CPU_REPORT)

bench-gpu: | results
	$(PYTHON) benchmarks/gpu.py > results/gpu.json.tmp
	mv results/gpu.json.tmp results/gpu.json

bench-verify: | results
	$(PYTHON) benchmarks/gpu.py --positions 1 4 8 16 17 > results/verify.json.tmp
	mv results/verify.json.tmp results/verify.json

bench-crossover: | results
	$(PYTHON) benchmarks/crossover.py > results/crossover.json.tmp
	mv results/crossover.json.tmp results/crossover.json
