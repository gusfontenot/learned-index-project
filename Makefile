# Build the C++ benchmarks and tests on macOS / Linux (Windows: build_cpp.bat).
#
#   make            build everything into build/
#   make test       build and run the C++ RMI correctness tests
#
# -ffp-contract=off stops the compiler fusing a*b+c into an FMA, which would make
# C++ predictions differ from Python's in the last bit and change leaf routing.

CXX      ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=off
INCLUDES  = -I cpp/include
HEADERS   = $(wildcard cpp/include/*.hpp)

BINS = build/benchmark_baselines build/benchmark_rmi build/test_rmi

all: $(BINS)

build/%: cpp/src/%.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

build:
	mkdir -p build

test: build/test_rmi
	./build/test_rmi

clean:
	rm -rf build

.PHONY: all test clean
