CXX ?= g++
CXXFLAGS ?= -O3 -march=native -Wall -Wextra

tinycm: tinycm.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f tinycm *.tcm *.out

.PHONY: clean
