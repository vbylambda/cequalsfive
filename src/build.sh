#!/bin/bash
# Builds ../render on Linux. Libraries come from ext/ (see scripts/fetch_dependencies.py), or from the folder named in $E.
cd "$(dirname "$0")" || exit 1
E=${E:-$(cd .. && pwd)/ext}
g++ -O3 -march=native -ffast-math -fno-finite-math-only -std=c++17 -w render.cpp -o ../render -I$E/embree/include -I$E/oidn/include -L$E/embree/lib -L$E/oidn/lib -lembree4 -lOpenImageDenoise -ltbb -ldl -lpthread -Wl,-rpath,$E/embree/lib:$E/oidn/lib
