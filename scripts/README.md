# embedding-gemma-2/scripts

## Overview
Provisioning scripts for `embedding-gemma-2`:
- `init_db.sql` creates the PostgreSQL role, database and extensions for the pgvector backend.
- `download_models.sh` is an idempotent Bash utility that downloads and SHA-256-verifies the Q4-quantized EmbeddingGemma 2 ONNX models (language backbone, vision encoder, audio encoder) and tokenizer/processor configuration files from Hugging Face (`onnx-community/embeddinggemma-2-ONNX`) into the local `models/` directory (or a custom `MODELS_DIR`).

## Interface
- `[download_models.sh]` — Standalone Bash CLI entrypoint (`#!/usr/bin/env bash`), taking no positional arguments.
- `[download_models.sh:MODELS_DIR]` — Optional environment variable overriding the destination directory; defaults to `${PROJECT_ROOT}/models` (`TARGET_DIR="${MODELS_DIR:-${PROJECT_ROOT}/models}"`).
- `[download_models.sh:REPO]`, `[download_models.sh:BASE_URL]` — Hugging Face source repository (`onnx-community/embeddinggemma-2-ONNX`) and base resolve URL (`https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/${REVISION}`).
- `[download_models.sh:HF_REVISION]` — Optional environment variable overriding the pinned commit revision. The expected SHA-256 values are hardcoded, so a revision with different files fails verification until they are updated.
- `[download_models.sh:download_file]` — Internal helper `download_file <remote_path> <local_name> <expected_sha256>` downloading 11 artifacts:
  - Main language/embedding backbone: `onnx/model_q4.onnx` -> `model_q4.onnx`, `onnx/model_q4.onnx_data` -> `model_q4.onnx_data`
  - Vision encoder: `onnx/vision_encoder_q4.onnx` -> `vision_encoder_q4.onnx`, `onnx/vision_encoder_q4.onnx_data` -> `vision_encoder_q4.onnx_data`
  - Audio encoder: `onnx/audio_encoder_q4.onnx` -> `audio_encoder_q4.onnx`, `onnx/audio_encoder_q4.onnx_data` -> `audio_encoder_q4.onnx_data`
  - Tokenizer & configs: `tokenizer.json`, `tokenizer_config.json`, `config.json`, `preprocessor_config.json`, `processor_config.json`
- `[init_db.sql]` — psql script run as a PostgreSQL superuser. Requires `-v egm_password=...`; optional `-v egm_db=...` (default `egm`) and `-v egm_user=...` (default `egm_app`).

## Invariants
- **Strict shell execution** (`[download_models.sh:set -euo pipefail]`): Aborts immediately on non-zero exit codes, unset variables, or pipeline failures.
- **Idempotent skip** (`[download_models.sh:download_file]`): Skips fetching if `${TARGET_DIR}/${local_name}` exists and its SHA-256 matches; on a mismatch the file is deleted and downloaded again.
- **Atomic staging** (`[download_models.sh:download_file]`): Downloads to `${dest}.part` via `curl -fL --progress-bar` and promotes to `${dest}` with `mv` only after the download succeeds and its SHA-256 matches; partial `.part` files never masquerade as complete artifacts.
- **Re-runnable database setup** (`[init_db.sql]`): Creates the role and database only if missing, and always resets the role's password to `egm_password`. A missing or empty `egm_password` aborts with a non-zero exit code before anything is changed.

## Side Effects
- **Directory creation** (`[download_models.sh:mkdir -p]`): Creates `${TARGET_DIR}` if missing.
- **Outbound HTTPS requests & disk writes** (`[download_models.sh:curl]`): Downloads up to 11 model/config files from `huggingface.co` into `${TARGET_DIR}/*.part` and renames (`mv`) each completed file to its final name.
- **Stdout output** (`[download_models.sh:echo]`): Logs progress banners, `[SKIP]`/`[DOWNLOAD]` statuses, and `curl` progress bars.
- **PostgreSQL changes** (`[init_db.sql]`): Creates or alters a login role, creates a database, enables `vector` and `pg_trgm`, and grants `USAGE, CREATE` on schema `public`.

## Verification
- Run: `bash -n scripts/download_models.sh` (syntax check) and `cargo test` (from `embedding-gemma-2` root; note `cargo test` exercises pure-logic tests without downloading models).
