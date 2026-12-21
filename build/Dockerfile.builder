# Builder image for libloom_text_embed: Ubuntu 24.04 with LLVM 22 (the library is built inside an hrx-system source tree).
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg git python3 python3-venv python3-pip g++-13 patchelf p7zip-full \
 && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor -o /usr/share/keyrings/llvm.gpg \
 && echo 'deb [signed-by=/usr/share/keyrings/llvm.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-22 main' > /etc/apt/sources.list.d/llvm.list \
 && apt-get update && apt-get install -y --no-install-recommends clang-22 lld-22 llvm-22 libclang-rt-22-dev \
 && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/lib/llvm-22/bin:/opt/host-tools:$PATH
WORKDIR /src
