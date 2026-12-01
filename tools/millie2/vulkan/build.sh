#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${VULKAN_HEADERS:?Set VULKAN_HEADERS to the Vulkan include directory}"
: "${GLSLC:?Set GLSLC to the shader compiler executable}"
: "${VULKAN_LIBRARY:?Set VULKAN_LIBRARY to the Vulkan loader library}"
exec python3 "$ROOT/build.py"
