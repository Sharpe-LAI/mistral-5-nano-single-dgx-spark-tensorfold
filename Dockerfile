# syntax=docker/dockerfile:1
# Dedicated TensorFold NemoChonk CUDA server for one GB10/SM12.1 device.
# The official Mistral checkpoint is mounted at runtime; it is not baked into this image.
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE} AS builder

ARG TF_REPO
ARG TF_REF
ARG ZIG_VERSION
ARG ZIG_SHA256
ARG TF_SM
ARG TF_RELEASE_URL
ARG TF_RELEASE_AARCH64_SHA256
# Optional cap on concurrent build jobs, passed to zig as -j<N>. Docker Desktop
# on macOS often caps the build VM at a few GiB; the CUDA compile can exhaust
# it. prepare.sh sets this to 1 on macOS; when unset, zig uses all cores.
ARG TF_BUILD_JOBS

RUN set -eux; \
    apt-get update -qq; \
    apt-get install -y --no-install-recommends ca-certificates curl git xz-utils; \
    rm -rf /var/lib/apt/lists/*; \
    curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" -o /tmp/zig.tar.xz; \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; \
    mkdir -p /opt/zig; \
    tar -xJf /tmp/zig.tar.xz --strip-components=1 -C /opt/zig; \
    rm -f /tmp/zig.tar.xz; \
    mkdir -p /tensorfold; \
    cd /tensorfold; \
    git init -q; \
    git remote add origin "${TF_REPO}"; \
    git fetch --depth 1 origin "${TF_REF}"; \
    git checkout -q --detach FETCH_HEAD

ARG GB10_TREE_MTP=0
COPY patches/gb10-phase2.patch patches/gb10-phase4.patch /tmp/
RUN set -eux; \
    cd /tensorfold; \
    if [ "$GB10_TREE_MTP" = 1 ]; then \
      test "$TF_SM" = 121; \
      git apply /tmp/gb10-phase2.patch; \
      git apply /tmp/gb10-phase4.patch; \
      export NVCC_PREPEND_FLAGS="-std=c++17"; \
    fi; \
    /opt/zig/zig build nemochonk-cuda-serve \
      -Dnemochonk-nvcc=/usr/local/cuda/bin/nvcc \
      -Dnemochonk-sm="${TF_SM}" \
      -Doptimize=fast \
      ${TF_BUILD_JOBS:+-j${TF_BUILD_JOBS}} \
      --prefix /opt/tensorfold/native

# The dedicated server needs the grammar library and notices from the matching
# official TensorFold release archive. Both downloads are SHA-256 verified.
RUN set -eux; \
    curl -fsSL "${TF_RELEASE_URL}" -o /tmp/tensorfold.tar.gz; \
    echo "${TF_RELEASE_AARCH64_SHA256}  /tmp/tensorfold.tar.gz" | sha256sum -c -; \
    mkdir -p /tmp/tensorfold-release /opt/tensorfold/native/lib /opt/tensorfold/share/doc/tensorfold; \
    tar -xzf /tmp/tensorfold.tar.gz --strip-components=1 -C /tmp/tensorfold-release; \
    cp -a /tmp/tensorfold-release/lib/libtfgrammar.so /opt/tensorfold/native/lib/; \
    cp -a /tmp/tensorfold-release/LICENSE /tmp/tensorfold-release/NOTICE \
          /tmp/tensorfold-release/THIRD_PARTY_NOTICES.md \
          /tmp/tensorfold-release/LICENSES \
          /opt/tensorfold/share/doc/tensorfold/ 2>/dev/null || true; \
    rm -rf /tmp/tensorfold.tar.gz /tmp/tensorfold-release

FROM ${BASE_IMAGE}
ARG TF_REF
ARG TF_SM
ARG GB10_TREE_MTP=0
# Keep the labels of the benchmark image so existing Spark builds are reusable.
LABEL tf.gb10_phase2="${GB10_TREE_MTP}" tf.gb10_phase4="${GB10_TREE_MTP}"
COPY --from=builder /opt/tensorfold /opt/tensorfold
RUN ln -sf /opt/tensorfold/native/bin/tensorfold-nemochonk /usr/local/bin/tensorfold-nemochonk && \
    /opt/tensorfold/native/bin/tensorfold-nemochonk --version || true

ENV LD_LIBRARY_PATH="/opt/tensorfold/native/lib:${LD_LIBRARY_PATH}" \
    CUDA_CACHE_PATH="/cache/nv" \
    TENSORFOLD_NO_UPDATE_CHECK="1"

LABEL org.opencontainers.image.title="Mistral 5 Nano single-Spark TensorFold" \
      org.opencontainers.image.source="https://github.com/ashhart/TensorFold" \
      tf.engine="tensorfold-nemochonk" \
      tf.ref="${TF_REF}" \
      tf.sm="${TF_SM}"

ENTRYPOINT ["tensorfold-nemochonk"]
