CXX ?= g++
CXXFLAGS ?= -O3 -fopenmp -std=c++17

.PHONY: all run clean

all: matmul_hunter

matmul_hunter: matmul_hunter.cpp
	$(CXX) $(CXXFLAGS) matmul_hunter.cpp -o matmul_hunter

run: matmul_hunter
	./matmul_hunter

clean:
	rm -f matmul_hunter
