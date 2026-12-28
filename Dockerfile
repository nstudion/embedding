# syntax=docker/dockerfile:1.7
#
# Targets:
#   runtime (default) — binary only; mount the models at /models
#   full              — binary + models baked in (models layer ~500 MB, fully self-contained)
#
#   docker build -t embedding-gemma-2 .
#   docker build -t embedding-gemma-2:full --target full .
#
# Debian (glibc) is required: ort downloads a prebuilt ONNX Runtime for *-unknown-linux-gnu
# at build time (x86_64 and aarch64 are both supported). That static library is built with
# GCC 14 and needs its libstdc++ (__cxa_call_terminate, ...), so use trixie, not bookworm.

ARG RUST_VERSION=1.99
ARG DEBIAN_SUITE=trixie

# --- build ------------------------------------------------------------------
FROM public.ecr.aws/docker/library/rust:${RUST_VERSION}-${DEBIAN_SUITE} AS builder
WORKDIR /src

# Compile dependencies (and download ONNX Runtime) against stub sources first, so this
# layer stays cached until Cargo.toml / Cargo.lock change.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src \
 && echo 'fn main() {}' > src/main.rs \
 && touch src/lib.rs \
 && cargo build --release --locked \
 && rm -rf src

COPY src ./src
# COPY keeps source mtimes, which can be older than the stubs; touch forces a rebuild.
RUN touch src/main.rs src/lib.rs \
 && cargo build --release --locked \
 && cp target/release/embedding-gemma-2 /usr/local/bin/embedding-gemma-2

# --- models (only used by the `full` target) --------------------------------
FROM public.ecr.aws/docker/library/debian:${DEBIAN_SUITE}-slim AS models
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
COPY scripts/download_models.sh /tmp/download_models.sh
RUN MODELS_DIR=/models bash /tmp/download_models.sh

# --- shared runtime base ----------------------------------------------------
FROM public.ecr.aws/docker/library/debian:${DEBIAN_SUITE}-slim AS base
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 egm \
 && mkdir -p /models /data /notes \
 && chown egm:egm /data
COPY --from=builder /usr/local/bin/embedding-gemma-2 /usr/local/bin/embedding-gemma-2
# NO_COLOR: plain logs in `docker logs`.
ENV EGM_MODEL_DIR=/models \
    NO_COLOR=1
WORKDIR /data
EXPOSE 8787
ENTRYPOINT ["embedding-gemma-2"]
CMD ["--help"]

# --- full: models baked in --------------------------------------------------
FROM base AS full
COPY --from=models /models /models
USER egm

# --- runtime: default (last stage) ------------------------------------------
FROM base AS runtime
USER egm
