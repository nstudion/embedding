#!/usr/bin/env bash
set -euo pipefail

# Script to download EmbeddingGemma-2 ONNX Q4 models and tokenizer files from Hugging Face
REPO="onnx-community/embeddinggemma-2-ONNX"
BASE_URL="https://huggingface.co/${REPO}/resolve/main"

# Target directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${MODELS_DIR:-${PROJECT_ROOT}/models}"   # override with MODELS_DIR=/path

mkdir -p "${TARGET_DIR}"

echo "=========================================================="
echo " Downloading EmbeddingGemma 2 ONNX Q4 Multimodal Models"
echo " Target directory: ${TARGET_DIR}"
echo "=========================================================="

download_file() {
    local remote_path="$1"
    local local_name="$2"
    local dest="${TARGET_DIR}/${local_name}"

    if [ -f "${dest}" ]; then
        echo "[SKIP] ${local_name} already exists."
    else
        echo "[DOWNLOAD] Fetching ${local_name}..."
        curl -fL --progress-bar "${BASE_URL}/${remote_path}" -o "${dest}.part" && mv "${dest}.part" "${dest}"
    fi
}

# 1. Main Language & Embedding Backbone (Q4)
download_file "onnx/model_q4.onnx" "model_q4.onnx"
download_file "onnx/model_q4.onnx_data" "model_q4.onnx_data"

# 2. Vision Encoder (Q4)
download_file "onnx/vision_encoder_q4.onnx" "vision_encoder_q4.onnx"
download_file "onnx/vision_encoder_q4.onnx_data" "vision_encoder_q4.onnx_data"

# 3. Audio Encoder (Q4)
download_file "onnx/audio_encoder_q4.onnx" "audio_encoder_q4.onnx"
download_file "onnx/audio_encoder_q4.onnx_data" "audio_encoder_q4.onnx_data"

# 4. Tokenizer & Configurations
download_file "tokenizer.json" "tokenizer.json"
download_file "tokenizer_config.json" "tokenizer_config.json"
download_file "config.json" "config.json"
download_file "preprocessor_config.json" "preprocessor_config.json"
download_file "processor_config.json" "processor_config.json"

echo "=========================================================="
echo " All models and configs downloaded successfully to ${TARGET_DIR}!"
echo "=========================================================="
