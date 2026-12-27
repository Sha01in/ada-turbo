# Linux and WSL2. Keep FTLC and GCC independent of the optional GPU stack.
FTLC ?= $(if $(wildcard ../ftlc/build/x64-linux/ftlc),../ftlc/build/x64-linux/ftlc,ftlc)
JOBS ?= 2
PYTHON ?= python3
BIN := build/linux
COMMON := -std=c++20 -Iinclude
HEADERS := include/ada_turbo/prompt_index.hpp
export PYTHONPATH := $(CURDIR)/python
export OMP_NUM_THREADS := 2

.PHONY: all check check-ftlc check-gcc check-gpu check-verify bench bench-gpu bench-verify

all: $(BIN)/ada-ftlc $(BIN)/ada-gcc

$(BIN) results:
	mkdir -p $@

$(BIN)/ada-ftlc: src/replay.cpp $(HEADERS) $(wildcard $(FTLC)) | $(BIN)
	"$(FTLC)" -j $(JOBS) $(COMMON) -O3 $< -o $@

$(BIN)/ada-gcc: src/replay.cpp $(HEADERS) | $(BIN)
	$(CXX) $(COMMON) -O3 -march=haswell -Wall -Wextra -Wpedantic $< -o $@

$(BIN)/test-ftlc-%: tests/prompt_index.cpp $(HEADERS) $(wildcard $(FTLC)) | $(BIN)
	"$(FTLC)" -j $(JOBS) $(COMMON) -O$* $< -o $@

$(BIN)/test-gcc-%: tests/prompt_index.cpp $(HEADERS) | $(BIN)
	$(CXX) $(COMMON) -O$* -march=haswell -Wall -Wextra -Wpedantic $< -o $@

check: check-ftlc check-gcc

check-ftlc: $(BIN)/test-ftlc-0 $(BIN)/test-ftlc-3 $(BIN)/ada-ftlc
	$(BIN)/test-ftlc-0
	$(BIN)/test-ftlc-3
	$(PYTHON) tests/test_cli.py $(BIN)/ada-ftlc

check-gcc: $(BIN)/test-gcc-0 $(BIN)/test-gcc-3 $(BIN)/ada-gcc
	$(BIN)/test-gcc-0
	$(BIN)/test-gcc-3
	$(PYTHON) tests/test_cli.py $(BIN)/ada-gcc

check-gpu:
	$(PYTHON) tests/test_gpu.py -v

check-verify: $(BIN)/ada-ftlc
	$(PYTHON) tests/test_verification.py $(BIN)/ada-ftlc -v

bench: all | results
	$(PYTHON) benchmarks/cpu.py $(BIN)/ada-ftlc $(BIN)/ada-gcc > results/cpu.json.tmp
	mv results/cpu.json.tmp results/cpu.json

bench-gpu: | results
	$(PYTHON) benchmarks/gpu.py > results/gpu.json.tmp
	mv results/gpu.json.tmp results/gpu.json

bench-verify: | results
	$(PYTHON) benchmarks/gpu.py --positions 1 4 8 16 17 > results/verify.json.tmp
	mv results/verify.json.tmp results/verify.json
