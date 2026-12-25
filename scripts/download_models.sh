#!/usr/bin/env bash
set -euo pipefail

# Script to download EmbeddingGemma-2 ONNX Q4 models and tokenizer files from Hugging Face
# Pinned to a verified commit revision; override with HF_REVISION if intentionally upgrading.
REPO="onnx-community/embeddinggemma-2-ONNX"
REVISION="${HF_REVISION:-daa72c51243991dfcaf9f9137d2c573d8f7790c0}"
BASE_URL="https://huggingface.co/${REPO}/resolve/${REVISION}"

# Target directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${MODELS_DIR:-${PROJECT_ROOT}/models}"   # override with MODELS_DIR=/path

mkdir -p "${TARGET_DIR}"

echo "=========================================================="
echo " Downloading EmbeddingGemma 2 ONNX Q4 Multimodal Models"
echo " Revision: ${REVISION}"
echo " Target directory: ${TARGET_DIR}"
echo "=========================================================="

sha256_file() {
    local file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${file}" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "${file}" | awk '{print $1}'
    else
        echo "Error: neither sha256sum nor shasum is installed" >&2
        exit 1
    fi
}

verify_checksum() {
    local file="$1"
    local expected="$2"
    local actual
    actual="$(sha256_file "${file}")"
    if [ "${actual}" != "${expected}" ]; then
        echo "[ERROR] SHA-256 mismatch for $(basename "${file}")" >&2
        echo "  expected: ${expected}" >&2
        echo "  actual:   ${actual}" >&2
        return 1
    fi
}

download_file() {
    local remote_path="$1"
    local local_name="$2"
    local expected_sha="$3"
    local dest="${TARGET_DIR}/${local_name}"

    if [ -f "${dest}" ]; then
        if verify_checksum "${dest}" "${expected_sha}"; then
            echo "[SKIP] ${local_name} exists and SHA-256 verified."
            return 0
        else
            echo "[RETRY] Re-downloading ${local_name} due to checksum mismatch..." >&2
            rm -f "${dest}"
        fi
    fi

    echo "[DOWNLOAD] Fetching ${local_name}..."
    curl -fL --progress-bar "${BASE_URL}/${remote_path}" -o "${dest}.part"
    if ! verify_checksum "${dest}.part" "${expected_sha}"; then
        rm -f "${dest}.part"
        exit 1
    fi
    mv "${dest}.part" "${dest}"
    echo "[OK] ${local_name} verified."
}

# 1. Main Language & Embedding Backbone (Q4)
download_file "onnx/model_q4.onnx" "model_q4.onnx" "f9eeba97acddf139b8ee2ddf04bc30dceafa88de93fadf74d7644e0d61a477a9"
download_file "onnx/model_q4.onnx_data" "model_q4.onnx_data" "c3975f2d1ab7a1878ae31a7d7a9b7804a827aff3800b60dfceafce21cac3df49"

# 2. Vision Encoder (Q4)
download_file "onnx/vision_encoder_q4.onnx" "vision_encoder_q4.onnx" "7ea284226d4938f0ad921ab091f1d80a9ca699aa802984ef5cd5eec4f4761d96"
download_file "onnx/vision_encoder_q4.onnx_data" "vision_encoder_q4.onnx_data" "0a9d6c927334f152a33dd90874f65d6ea5228999abe6a450d3f7813677fa704c"

# 3. Audio Encoder (Q4)
download_file "onnx/audio_encoder_q4.onnx" "audio_encoder_q4.onnx" "c4cce3370e72262280d00293cac038896050a03a8e9a27e10b061ca97510296e"
download_file "onnx/audio_encoder_q4.onnx_data" "audio_encoder_q4.onnx_data" "ba9328e6341360974083085b44b2bba265003bda564740f7c4c23ed9928f17e2"

# 4. Tokenizer & Configurations
download_file "tokenizer.json" "tokenizer.json" "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"
download_file "tokenizer_config.json" "tokenizer_config.json" "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874"
download_file "config.json" "config.json" "8d011bfe08b5e345bbe0b81e5c6fd02c381920b345b986047bc2a33ce7b90d1d"
download_file "preprocessor_config.json" "preprocessor_config.json" "9344893f8d0573a46ebb2ca54c03f56d044cea194c8dcfb1f4d652240ac21daa"
download_file "processor_config.json" "processor_config.json" "168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c"

echo "=========================================================="
echo " All models and configs downloaded and verified in ${TARGET_DIR}!"
echo "=========================================================="
