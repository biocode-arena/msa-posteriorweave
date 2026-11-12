#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -march=native -funroll-loops -fopenmp -std=c++17 msa.cpp -o msa_align
