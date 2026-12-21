#!/bin/bash
set -e
cd /src
git config --global --add safe.directory "*"
pip install -q --break-system-packages cmake ninja 2>/dev/null || pip install -q cmake ninja
cmake --version | head -1
cmake -G Ninja -S /src -B /build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DIREE_ENABLE_POSITION_INDEPENDENT_CODE=ON \
  -DIREE_BUILD_TESTS=OFF -DIREE_ENABLE_WERROR_FLAG=OFF -DLIBHRX_BUILD=OFF \
  -DIREE_HAL_DRIVER_AMD_XDNA=OFF -DLOOM_TARGET_ALL_AMD_GPU=ON \
  -DIREE_CMAKE_TRY_FILE=/embed/loom_text_embed.cmake
nice -n 15 ninja -C /build -j12 loom_text_embed loom-serve
ls -la /build/libloom_text_embed.so
echo BUILD-OK
