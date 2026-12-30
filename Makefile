CXX ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17

.PHONY: all verify clean

all: matmul_hunter frontier_assault world_record_hunter

matmul_hunter: matmul_hunter.cpp
	$(CXX) $(CXXFLAGS) matmul_hunter.cpp -o matmul_hunter

frontier_assault: frontier_assault.cpp
	$(CXX) $(CXXFLAGS) frontier_assault.cpp -o frontier_assault

world_record_hunter: world_record_hunter.cpp
	$(CXX) $(CXXFLAGS) world_record_hunter.cpp -o world_record_hunter

verify:
	python3 verify_55_additions.py

clean:
	rm -f matmul_hunter frontier_assault world_record_hunter *.o
