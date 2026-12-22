#!/usr/bin/env bash
# [Linux] Build llama-server for a GTX 16-series card (Turing without tensor cores).
#
# llama.cpp itself recommends this build for these cards: its Pascal int8 path
# (compute_61 + GGML_CUDA_FORCE_MMQ). CUDA 13 can no longer compile compute_61, so
# the build runs in NVIDIA's CUDA 12.9 container and the host's CUDA is untouched.
# Same commit as the Windows build it is compared with. Takes about 15 minutes.
set -euo pipefail
COMMIT="${LLAMA_COMMIT:-72a780e6a}"        # b12974
ROOT="${LLM_HOME:-$HOME/llm}"
IMAGE=docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04
command -v podman >/dev/null || { echo "podman is required (Fedora Workstation ships it)" >&2; exit 1; }
mkdir -p "$ROOT/src" "$ROOT/cuda12" "$ROOT/models"
[[ -d "$ROOT/src/llama.cpp" ]] || git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$ROOT/src/llama.cpp"
git -C "$ROOT/src/llama.cpp" checkout -q "$COMMIT"
podman run --rm -i --security-opt label=disable -v "$ROOT/src/llama.cpp:/src:ro" -v "$ROOT/cuda12:/out" "$IMAGE" bash -s <<'IN'
set -eo pipefail
apt-get update -qq && apt-get install -y -qq cmake ninja-build git >/dev/null
git config --global --add safe.directory /src
# The driver's libcuda is not in the image; its stub is enough to link against.
ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so.1
cmake -S /src -B /out/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_NCCL=OFF -DGGML_NATIVE=ON \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'
cmake --build /out/build -j 8 --target llama-bench llama-server
cp -L /usr/local/cuda/lib64/lib{cudart,cublas,cublasLt}.so.12 /out/build/bin/
IN
"$ROOT/cuda12/build/bin/llama-server" --version
