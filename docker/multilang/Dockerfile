# Pinned environment for the multi-language BBOB study (issue #279).
#
# Build from the repository root:
#   docker build -f docker/multilang/Dockerfile -t blade-multilang .
# Check (no LLM calls), then run, with the results on the host:
#   docker run --rm --network host -v "$PWD/results:/blade/results" \
#       blade-multilang uv run iohblade run examples/configs/multilang_bbob.yml
# --network host lets the container reach an Ollama server on the host.
#
# The compilers are pinned below; IOH, Eigen, the Rust crates and gonum are
# pinned by iohblade.native and built into the image by `iohblade native
# setup`. `iohblade check` records the compiler versions it used.
ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ARG RUST_VERSION=1.97.0
ARG GO_VERSION=1.24.7
ARG UV_VERSION=0.7.19
ARG PYTHON_VERSION=3.12

ENV DEBIAN_FRONTEND=noninteractive
# g++ 13.3 is the compiler of Ubuntu 24.04.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
RUN curl -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain ${RUST_VERSION}
# TARGETARCH (amd64 or arm64) is set by BuildKit; rustup and uv pick the
# architecture themselves.
ARG TARGETARCH
RUN curl -sSfL https://go.dev/dl/go${GO_VERSION}.linux-${TARGETARCH:-amd64}.tar.gz \
    | tar -C /usr/local -xz
RUN curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh \
    | env UV_INSTALL_DIR=/usr/local/bin sh
ENV PATH=/opt/cargo/bin:/usr/local/go/bin:$PATH

WORKDIR /blade
ENV UV_PYTHON=${PYTHON_VERSION} \
    IOHBLADE_NATIVE_CACHE=/opt/iohblade/native \
    XDG_CACHE_HOME=/opt/cache
COPY . .
RUN uv sync --no-group apple-silicon \
    && uv run iohblade native setup \
    && uv run iohblade check examples/configs/multilang_bbob.yml

CMD ["uv", "run", "iohblade", "native", "status"]
