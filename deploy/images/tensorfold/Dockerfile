# The fleet's TensorFold images, one stage chain per BUILD (the pin names the build's TARGET; the native pin names none,
# so the LAST stage stays the native image):
#
# native — the mia-ai recipe's image (BASE: TensorFold zig-flashnext + the recipe's patch set, built and published by
# MiaAI-Lab), with tensorfold-native rebuilt from the SAME tree plus the fleet's patches. Everything else in BASE (the
# Triton kernel set, the Python tree the vision helper runs, the CUDA/torch userland) is kept as published.
#
# mia27b — the MiaAI-Lab Qwen3.8-27B recipe's published image (TensorFold v0.6.0 + its five patches), pulled by digest and
# LABELLED with its pins — nothing rebuilt: its own Dockerfile pip-installs an unpinned package, so a rebuild would not
# be these bits. One stage, no RUN.
#
# inkling2 — the Inkling 2 Mini recipe (Inkling-2-Mini-DGX-Spark-TensorFold): a DIFFERENT TensorFold tree (the C4 head,
# PR #4441) over the recipe's nvcr PyTorch base, built entirely here — stages inkling_codecs, inkling_build, inkling2.
#
# flashnext1 — the Qwen3.8 Flash Next single-DGX-Spark recipe (Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold): TensorFold's
# v1.2.7 release tree plus the recipe's 13 patches, over the same nvcr PyTorch base as inkling2, built entirely here —
# stages inkling_codecs (the SAME decoder stage inkling2 uses), flashnext1_build, flashnext1. Video (libtfvideo over a
# static FFmpeg) and PDF (libpdfium) are left out: the recipe builds them for VIDEO=1 / PDF=1, both off by default, and
# the engine loads each by dlopen only when asked, so a server without them starts and refuses just those parts.
#
# Every pin (the base and its id, the tree, the Zig) is the build's and the accelerator's, in <build>.<accelerator>.env
# beside this file — none is defaulted here. Build with deploy/images/build.sh tensorfold <build> <accelerator>
# remote <build-box> [<box> ...] (deploy/tensorfold/image/build.sh pins the pair's cell).
#
# Applied after the recipe's patches (each made against the tree the ones before it leave):
#   0013-anthropic-merge-late-system  /v1/messages answered every Claude Code turn 400 "the model's chat template does
#                                     not support mid-conversation system messages": Claude Code sends its reminders
#                                     as a trailing `role: system` message and Qwen3.8's template renders no later
#                                     system message. On such a template every system text now joins the leading
#                                     system message ("\n", inline texts stripped), as SGLang's and vLLM's Anthropic
#                                     adapters do (`_merge_inline_system`); a template that renders late system text
#                                     keeps it in place as before (2026-10-29)
#   0014-work-counters                /metrics published no pass, computed-prompt or busy-time figure, so the panel's
#                                     COMPUTE and PREFILL tiles had nothing to draw from (operator 2026-10-29: "Explain
#                                     why other stats are still empty"). The lane core's backend is wrapped in a counter
#                                     (core/lanes/counting.zig: decode forwards, rows verified, the last forward's
#                                     streams and context, seconds inside the backend); the Flash-Next engine counts its
#                                     committed prompt chunks and their rows (cuda_engine `notePromptChunk`); /metrics
#                                     renders them (decode_passes_total, prompt_passes_total, prompt_tokens_computed_total,
#                                     prompt_tokens_cached_total, verify_rows_total, decode_streams, decode_context_tokens,
#                                     verify_width, busy_seconds_total, request_prefill_computed_tokens_total)
ARG BASE
FROM ${BASE:?pass--build-arg-BASE=the-mia-ai-image} AS build
# Every git URL this build dials is https, so git's `ext::` transport — an arbitrary helper git would exec — is
# refused in every stage that runs git.
ENV GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=protocol.ext.allow GIT_CONFIG_VALUE_0=never
# Zig's tarball for the build platform (ZIG_PLATFORM: aarch64-linux on an arm64 host), held to its checksum.
ARG ZIG_VERSION
ARG ZIG_PLATFORM
ARG ZIG_SHA256
RUN : "${ZIG_VERSION:?}" "${ZIG_PLATFORM:?}" "${ZIG_SHA256:?}" && \
    curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_PLATFORM}-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz
ARG TF_REPO
ARG TF_REF
ARG RECIPE_REPO
ARG RECIPE_REF
RUN : "${TF_REPO:?}" "${TF_REF:?}" "${RECIPE_REPO:?}" "${RECIPE_REF:?}" && \
    git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "${TF_REF}" && \
    git init -q /recipe && cd /recipe && git remote add origin "${RECIPE_REPO}" && \
    git fetch -q origin && git checkout -q --detach "${RECIPE_REF}" && \
    cd /tensorfold && for p in /recipe/patches/*.patch; do git apply "$p" || exit 1; done
COPY *.patch /opt/fleet-patches/
RUN cd /tensorfold && for p in /opt/fleet-patches/*.patch; do git apply --verbose "$p" || exit 1; done
# Build gate: TensorFold's own server unit tests (the fleet patches' among them), as zig/tests/server/zig_test.sh runs them,
# and the lane core's (0014's counter among them).
RUN cd /tensorfold && ZIG=/opt/zig/zig bash zig/tests/server/zig_test.sh && \
    /opt/zig/zig test -lc zig/src/core/lanes/lanes.zig
# The recipe's own build line, into a fresh prefix.
RUN cd /tensorfold && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tf-fleet \
      -j"$(nproc)" fatbins install native && \
    test -x /opt/tf-fleet/native/bin/tensorfold-native

# ── THE INKLING2 BUILD ─────────────────────────────────────────────────────────────────────────────
# The C4 tree is another TensorFold lineage than the flash-next tree the fleet patches 0013/0014 were made against,
# and they do not apply to it (git apply --check on the recipe-patched tree). It needs no 0013: its /v1/messages
# translator keeps a mid-conversation system message in place, in the template's late-system role, where it follows a
# user turn and ends the conversation or precedes an assistant turn — the shape Claude Code sends, a tool result before
# it included (a gate of this build: inkling2-late-system-test.diff). Any other place is its 400,
# "mid-conversation system messages must follow a user turn and precede an assistant or end". Its
# /metrics publishes no pass counters yet — porting the COMPUTE-tile counters to this tree is a follow-up.
# Everything else is the recipe's own build (scripts/prepare.sh @ RECIPE_REF):
# the pinned decoders, the Zig, the build line with -Dnative-fp-decode, and libtfgrammar.so over xgrammar at its
# pinned commit. What the fleet adds: `tensorfold` on PATH beside tensorfold-native (the node's entrypoint names it,
# deploy/standalone/node-engine.tensorfold.yml), the image's OWN serve defaults as EDGE_NODE_TF_FLAGS — the recipe's
# measured defaults: thinking on and `--kv-cache fp8`, which THIS tree takes as a serve flag, not the native image's
# TENSORFOLD_KV_DTYPE env (the node's entrypoint word-splits this variable) — the recipe's measured kernel env
# (TF_INKLING2_* on: its published accuracy figures were taken with them) and its 9 GiB memory floor, and the
# tf.patches label = the recipe's own image_hash (PATCHES_HASH).
FROM ${BASE} AS inkling_codecs
# PNG is built into the engine; JPEG and WebP images go through these two pinned decoders, which the engine loads from
# <binary dir>/../lib. aarch64: libjpeg-turbo's NEON code builds with gcc's assembler, so no nasm.
ARG JPEG_SHA256
ARG WEBP_SHA256
RUN : "${JPEG_SHA256:?}" "${WEBP_SHA256:?}" && apt-get update && \
    apt-get install -y --no-install-recommends cmake make && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /opt/codecs/lib /opt/codecs/doc && \
    curl -fsSL --retry 3 -o /tmp/libjpeg-turbo.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz" && \
    echo "${JPEG_SHA256}  /tmp/libjpeg-turbo.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/libjpeg-turbo.tar.gz -C /tmp && \
    cmake -S /tmp/libjpeg-turbo-3.1.4.1 -B /tmp/build-jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON && \
    cmake --build /tmp/build-jpeg --target turbojpeg -j"$(nproc)" && \
    cp -a /tmp/build-jpeg/libturbojpeg.so.0* /opt/codecs/lib/ && \
    cp /tmp/libjpeg-turbo-3.1.4.1/LICENSE.md /opt/codecs/doc/libjpeg-turbo-LICENSE.md && \
    curl -fsSL --retry 3 -o /tmp/libwebp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz" && \
    echo "${WEBP_SHA256}  /tmp/libwebp.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/libwebp.tar.gz -C /tmp && \
    cmake -S /tmp/libwebp-1.6.0 -B /tmp/build-webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF && \
    cmake --build /tmp/build-webp --target webpdecoder -j"$(nproc)" && \
    cp -a /tmp/build-webp/libwebpdecoder.so.3* /opt/codecs/lib/ && \
    cp /tmp/libwebp-1.6.0/COPYING /opt/codecs/doc/libwebp-BSD-3-Clause.txt && \
    rm -rf /tmp/libjpeg-turbo* /tmp/build-jpeg /tmp/libwebp* /tmp/build-webp

FROM ${BASE} AS inkling_build
# git's ext transport refused here too (the build stage above; the xgrammar clone below).
ENV GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=protocol.ext.allow GIT_CONFIG_VALUE_0=never
# Zig's tarball for the build platform, held to its checksum (the recipe's own download line, platform from the pin).
ARG ZIG_VERSION
ARG ZIG_PLATFORM
ARG ZIG_SHA256
RUN : "${ZIG_VERSION:?}" "${ZIG_PLATFORM:?}" "${ZIG_SHA256:?}" && \
    curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_PLATFORM}-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
ARG RECIPE_REPO
ARG RECIPE_REF
RUN : "${TF_REPO:?}" "${TF_REF:?}" "${RECIPE_REPO:?}" "${RECIPE_REF:?}" && \
    git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "${TF_REF}" && \
    git init -q /recipe && cd /recipe && git remote add origin "${RECIPE_REPO}" && \
    git fetch -q origin && git checkout -q --detach "${RECIPE_REF}" && \
    cd /tensorfold && for p in /recipe/patches/*.patch; do git apply --check "$p" && git apply "$p" || exit 1; done
# The pin is held to the checkout, not the other way round: the recipe's OWN image_hash() (patches + prepare.sh +
# its pins) must equal PATCHES_HASH, or this checkout is not the patch set the pin and the tag name.
ARG PATCHES_HASH
RUN cd /recipe && test "$(bash -c 'source scripts/config.sh >/dev/null; image_hash')" = "${PATCHES_HASH:?}" || { \
      echo "inkling2: the recipe checkout at RECIPE_REF is not image_hash ${PATCHES_HASH}"; exit 1; }
# Where /v1/messages takes a system message (this stage's head comment), run in the tree's own server harness before
# anything is built: five shapes answered, three refused, and the tree's own tests of the `tool_reference` blocks
# Claude Code's ToolSearch returns (an engine without them answers every later turn 400). On a copy — the tree that ships stays the recipe's.
COPY inkling2-late-system-test.diff /tmp/
RUN cp -a /tensorfold /late-system && cd /late-system && git apply --check /tmp/inkling2-late-system-test.diff && \
    git apply /tmp/inkling2-late-system-test.diff && /opt/zig/zig build test-fleet-late-system -j"$(nproc)" && \
    rm -rf /late-system
# The recipe's build line: the kernels are embedded in the binary (fatbins + native, no install), the FP4/FP8 expert
# and projection kernels decode their codes with PTX ISA 9.2's native cvt instructions on sm_121a (nvcc 13.2+).
ARG NATIVE_FP_DECODE
RUN : "${NATIVE_FP_DECODE:?}" && cd /tensorfold && NFP=false && if [ "${NATIVE_FP_DECODE}" = 1 ]; then NFP=true; fi && \
    /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast -Dnative-fp-decode=$NFP --prefix /opt/tf-inkling \
      -j"$(nproc)" fatbins native && \
    test -x /opt/tf-inkling/native/bin/tensorfold-native
# libtfgrammar.so (structured output, required tool calls) from the patched tree's tf_grammar.cc over xgrammar
# v0.2.8 at its pinned commit; the engine finds it in <binary dir>/../lib, i.e. /opt/tf-inkling/native/lib.
# The recipe's patch 0013 (its own numbering) turns xgrammar's compile cache off (a v0.2.8 bug).
ARG XGRAMMAR_REPO
ARG XGRAMMAR_TAG
ARG XGRAMMAR_REF
RUN : "${XGRAMMAR_REPO:?}" "${XGRAMMAR_TAG:?}" "${XGRAMMAR_REF:?}" && \
    git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules "${XGRAMMAR_REPO}" /opt/xgrammar && \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "${XGRAMMAR_REF}" && \
    cd /tensorfold && /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=ReleaseFast --prefix /opt/tf-inkling -j"$(nproc)" && \
    test -s /opt/tf-inkling/native/lib/libtfgrammar.so && \
    mkdir -p /opt/tf-inkling/share/doc/tensorfold/LICENSES-grammar && \
    cp /opt/xgrammar/LICENSE /opt/tf-inkling/share/doc/tensorfold/LICENSES-grammar/xgrammar-Apache-2.0.txt && \
    cp /opt/xgrammar/NOTICE /opt/tf-inkling/share/doc/tensorfold/LICENSES-grammar/xgrammar-NOTICE.txt && \
    cp /opt/xgrammar/3rdparty/dlpack/LICENSE /opt/tf-inkling/share/doc/tensorfold/LICENSES-grammar/dlpack-Apache-2.0.txt
RUN mkdir -p /opt/tf-inkling/share/doc/tensorfold && cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tf-inkling/share/doc/tensorfold/ || exit 1; fi; done

FROM ${BASE} AS inkling2
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=inkling_build /opt/tf-inkling /opt/tensorfold
COPY --from=inkling_codecs /opt/codecs/lib/ /opt/tensorfold/native/lib/
COPY --from=inkling_codecs /opt/codecs/doc/ /opt/tensorfold/share/doc/tensorfold/LICENSES-codecs/
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native && \
    ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold
ENV EDGE_NODE_TF_FLAGS="--thinking --kv-cache fp8" \
    TF_INKLING2_ATTN_FP8=1 \
    TF_INKLING2_PREFILL_TC=1 \
    TF_INKLING2_ATTN_FP8_TC=1 \
    TENSORFOLD_MEMORY_RESERVE_GIB=9 \
    CUDA_CACHE_PATH=/cache/nv
WORKDIR /workspace
ARG FLEET_PATCHES
ARG PATCHES_HASH
RUN : "${FLEET_PATCHES:?}" "${PATCHES_HASH:?}"
LABEL tf.fleet.patches=${FLEET_PATCHES} tf.patches=${PATCHES_HASH} tf.kernels=embedded

# ── THE FLASHNEXT1 BUILD ───────────────────────────────────────────────────────────────────────────────
# The recipe's own Dockerfile (scripts/prepare.sh at RECIPE_REF) in this file's terms: its `codecs` stage is
# inkling_codecs above (same libjpeg-turbo 3.1.4.1 and libwebp 1.6.0, same checksums), its `build` stage is below minus
# FFmpeg/video, its `grammar` stage is the release archive's prebuilt libtfgrammar.so held to TF_RELEASE_AARCH64_SHA256.
FROM ${BASE} AS flashnext1_build
ENV GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=protocol.ext.allow GIT_CONFIG_VALUE_0=never
ARG ZIG_VERSION
ARG ZIG_PLATFORM
ARG ZIG_SHA256
RUN : "${ZIG_VERSION:?}" "${ZIG_PLATFORM:?}" "${ZIG_SHA256:?}" && \
    curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_PLATFORM}-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
ARG RECIPE_REPO
ARG RECIPE_REF
RUN : "${TF_REPO:?}" "${TF_REF:?}" "${RECIPE_REPO:?}" "${RECIPE_REF:?}" && \
    git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "${TF_REF}" && \
    git init -q /recipe && cd /recipe && git remote add origin "${RECIPE_REPO}" && \
    git fetch -q origin && git checkout -q --detach "${RECIPE_REF}" && \
    cd /tensorfold && for p in /recipe/patches/*.patch; do git apply --check "$p" && git apply "$p" || exit 1; done
# The pin is held to the checkout: the recipe's OWN image_hash() (patches + prepare.sh's Dockerfile + its pins) must equal PATCHES_HASH.
ARG PATCHES_HASH
RUN cd /recipe && test "$(bash -c 'source scripts/config.sh >/dev/null; image_hash')" = "${PATCHES_HASH:?}" || { \
      echo "flashnext1: the recipe checkout at RECIPE_REF is not image_hash ${PATCHES_HASH}"; exit 1; }
# The recipe's build line without `video`: the kernels are embedded in the binary (fatbins + native).
RUN cd /tensorfold && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tf-flashnext1 \
      -j"$(nproc)" fatbins native && \
    test -x /opt/tf-flashnext1/native/bin/tensorfold-native
# libtfgrammar.so (structured output, required tool calls): the release archive of TF_RELEASE_VERSION (the release that
# matches TF_REF), checked against its SHA-256, with xgrammar's notices; the engine finds it in <binary dir>/../lib.
ARG TF_RELEASE_VERSION
ARG TF_RELEASE_AARCH64_SHA256
RUN : "${TF_RELEASE_VERSION:?}" "${TF_RELEASE_AARCH64_SHA256:?}" && mkdir -p /opt/tfrel && cd /tmp && \
    curl -fsSL --retry 3 -o tf-rel.tar.gz "https://github.com/ashhart/TensorFold/releases/download/v${TF_RELEASE_VERSION}/tensorfold-${TF_RELEASE_VERSION}-linux-aarch64.tar.gz" && \
    echo "${TF_RELEASE_AARCH64_SHA256}  tf-rel.tar.gz" | sha256sum -c - && \
    tar -xzf tf-rel.tar.gz -C /opt/tfrel --strip-components=1 \
      tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/lib/libtfgrammar.so \
      tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/xgrammar-Apache-2.0.txt \
      tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/xgrammar-NOTICE.txt \
      tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/dlpack-Apache-2.0.txt && \
    test -s /opt/tfrel/lib/libtfgrammar.so && rm -f tf-rel.tar.gz && \
    mkdir -p /opt/tf-flashnext1/native/lib && cp /opt/tfrel/lib/libtfgrammar.so /opt/tf-flashnext1/native/lib/libtfgrammar.so && \
    mkdir -p /opt/tf-flashnext1/share/doc/tensorfold/LICENSES-grammar && \
    cp /opt/tfrel/LICENSES/* /opt/tf-flashnext1/share/doc/tensorfold/LICENSES-grammar/
RUN cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tf-flashnext1/share/doc/tensorfold/ || exit 1; fi; done

# The image's OWN serve defaults, baked as the node's compose reads them (EDGE_NODE_TF_FLAGS, word-split; the recipe's
# start.sh passes the same flags): thinking on, fp8 KV, its sampling defaults, a default reply limit of 32,768 tokens (a
# request may state another) and a request's image limits (50 images, 16,384 tokens; read only under --vision). The
# kernel and memory environment is the recipe's scripts/config.sh exports that are not the engine's own defaults, less
# those no code of the pinned engine reads (TENSORFOLD_VISION_WORKSPACE_MIB is in its docs alone).
# `--prompt-cache-gib 1.7`: the engine sizes its prompt cache at start from whatever memory is FREE above its reserve
# (the recipe's README: "a cap, not a reservation"), and that is memory the fleet's fit never counts. The flag names it
# the size that RAN: measured 2026-12-20 on one GB10 at --context 131072 --parallel 2, `--prompt-cache-gib 4` was asked and
# the engine cut it to 1.7 GiB (1,719 MiB) because only 7.0 GiB were left; library/measurements.json counts that 1.7 GiB.
# A kept prompt needing more than that is not kept (122,507 tokens need 2,316 MiB), so a follow-up on it is read again.
FROM ${BASE} AS flashnext1
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=flashnext1_build /opt/tf-flashnext1 /opt/tensorfold
COPY --from=inkling_codecs /opt/codecs/lib/ /opt/tensorfold/native/lib/
COPY --from=inkling_codecs /opt/codecs/doc/ /opt/tensorfold/share/doc/tensorfold/LICENSES-codecs/
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native && \
    ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold
# TENSORFOLD_MEMORY_RESERVE_GIB=17, not the publisher's 9 (inkling2's stays 9): the engine checks it ONLY at start
# (zig/src/native/cuda.zig:256, :339) and nothing re-checks free memory when a stream is opened (`Lane` open,
# families/flashnext/cuda_lanes.zig:279). In the one measured run (reserve 14) memory outside the engine's own count took
# the box 1.6 GiB under it (lowest MemAvailable 12.4 GiB); whether that was the engine's memory outside the GPU or other
# programs is not known. 17 = the 12 GiB default danger floor of a memory guard + a 3 GiB margin + that 1.6 GiB, rounded
# up: the lowest would be about 15.4 GiB (calculated, not run). The 3 GiB is about twice the median drop of other
# programs' memory in the hour after a start (1.6 GiB); it does NOT cover their large drops (9 to 12 GiB were seen).
ENV EDGE_NODE_TF_FLAGS="--thinking --kv-cache fp8 --max-tokens 32768 --temperature 1.0 --top-p 0.95 --top-k 20 --vision-max-images 50 --vision-image-tokens 16384 --prompt-cache-gib 1.7" \
    TENSORFOLD_LIBTURBOJPEG=/opt/tensorfold/native/lib/libturbojpeg.so.0 \
    TENSORFOLD_LIBWEBP=/opt/tensorfold/native/lib/libwebpdecoder.so.3 \
    TF_FLASHNEXT_CHUNK=3072 \
    TF_FLASHNEXT_DRAFTS=6 \
    TF_FLASHNEXT_WARM_AHEAD=1 \
    TF_FLASHNEXT_PROMPT_EXPERT_TILE=2 \
    TF_FLASHNEXT_PROMPT_MX128=1024 \
    TF_FLASHNEXT_HC_UPMIX=1 \
    TF_FLASHNEXT_HEAD_TWOSTAGE=1 \
    TF_FLASHNEXT_ATTN_RAW=1 \
    TF_FLASHNEXT_WARM_ASYNC=1 \
    TF_FLASHNEXT_TABLE_WARM=1 \
    TF_FLASHNEXT_CONFIDENCE=-0.4 \
    TF_FLASHNEXT_SHARED_DRAFTS=0 \
    TF_FLASHNEXT_DRAFT_HEAD=affine4 \
    TENSORFOLD_MEMORY_RESERVE_GIB=17 \
    TENSORFOLD_NO_UPDATE_CHECK=1 \
    HF_HOME=/root/.cache/huggingface \
    CUDA_CACHE_PATH=/cache/nv
WORKDIR /workspace
ARG FLEET_PATCHES
ARG PATCHES_HASH
RUN : "${FLEET_PATCHES:?}" "${PATCHES_HASH:?}"
LABEL tf.fleet.patches=${FLEET_PATCHES} tf.patches=${PATCHES_HASH} tf.kernels=embedded

# ── THE HIP141 BUILD ───────────────────────────────────────────────────────────────────────────────
# TensorFold v1.4.1 (the upstream tag, no recipe and no fleet patches: 0013/0014 are the flash-next tree's, and this
# tree's own /v1/messages and /metrics are upstream's) built as `native-hip` for ONE AMD arch (HIP_ARCH) over a ROCm
# dev base. The signed release archives are CUDA-only (their RUNTIME.md: "built-in CUDA kernels"), so the HIP server is
# compiled here, with upstream's own build line (docs/recipes/qwen3.8-flash-next.md "Native HIP on a Strix Halo iGPU").
# libtfgrammar (structured output, required tool calls) is the SAME version's release archive's lib/, held to the
# archive's sha256 (TF_ARCHIVE_SHA256) and its files to the archive's own SHA256SUMS — the build line makes no grammar.
FROM ${BASE} AS hip141_build
ENV GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=protocol.ext.allow GIT_CONFIG_VALUE_0=never
# The ROCm dev base ships no git (`git: not found`, 2026-12-08); the build stage only.
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
ARG ZIG_VERSION
ARG ZIG_PLATFORM
ARG ZIG_SHA256
RUN : "${ZIG_VERSION:?}" "${ZIG_PLATFORM:?}" "${ZIG_SHA256:?}" && \
    curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_PLATFORM}-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz
ARG TF_REPO
ARG TF_REF
RUN : "${TF_REPO:?}" "${TF_REF:?}" && \
    git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "${TF_REF}"
ARG HIP_ARCH
RUN : "${HIP_ARCH:?}" && cd /tensorfold && \
    /opt/zig/zig build native-hip -Dhip=true -Dhip-arch="${HIP_ARCH}" -Dhipcc=/opt/rocm/bin/hipcc -Doptimize=ReleaseFast \
      -j"$(nproc)" && \
    test -x zig-out/native-hip/bin/tensorfold-native && \
    mkdir -p /opt/tf-hip/bin /opt/tf-hip/lib /opt/tf-hip/share/doc/tensorfold && \
    cp zig-out/native-hip/bin/tensorfold-native /opt/tf-hip/bin/ && \
    for f in LICENSE LICENSES NOTICE THIRD_PARTY_NOTICES.md; do cp -a "$f" /opt/tf-hip/share/doc/tensorfold/ || exit 1; done
ARG TF_VERSION
ARG TF_ARCHIVE_PLATFORM
ARG TF_ARCHIVE_SHA256
RUN : "${TF_VERSION:?}" "${TF_ARCHIVE_PLATFORM:?}" "${TF_ARCHIVE_SHA256:?}" && \
    a="tensorfold-${TF_VERSION}-${TF_ARCHIVE_PLATFORM}.tar.gz" && \
    curl -fsSL -o "/tmp/$a" "https://github.com/ashhart/TensorFold/releases/download/v${TF_VERSION}/$a" && \
    echo "${TF_ARCHIVE_SHA256}  /tmp/$a" | sha256sum -c - && \
    mkdir /tmp/rel && tar -xzf "/tmp/$a" -C /tmp/rel --strip-components=1 && \
    cd /tmp/rel && sha256sum --quiet -c SHA256SUMS && \
    cp lib/libtfgrammar.so /opt/tf-hip/lib/ && rm -rf /tmp/rel "/tmp/$a"

FROM ${BASE} AS hip141
COPY --from=hip141_build /opt/tf-hip /opt/tensorfold/native
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native && \
    ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold
# The engine dlopens "libamdhip64.so" by bare name (zig/src/hip/runtime.zig), and the ROCm dev base puts /opt/rocm/lib
# on no loader path: without this every start refuses "HIP device 0 is not a GPU this engine supports" (2026-12-08).
# EDGE_NODE_TF_FLAGS, the image's own serve defaults (the node's entrypoint word-splits it): the prompt cache held to
# 4 GiB — the engine's own default is up to 16 GiB, sized from what is free at start, and on a shared unified-memory
# box that is memory the fleet's fit never counted (library/measurements.json counts these 4 GiB).
# TENSORFOLD_MEMORY_RESERVE_GIB: what its start keeps free, PINNED at the 12.5 GiB its own rule (max(4 GiB, a tenth of
# MemTotal), zig/src/native/cuda_memory.zig reserveBytes) chose on a 124.9 GiB Radeon 8060S box, 2026-12-08: that
# card's memory is the box's (types/radeon8060s.yml memory_gb null), so the fleet's fit could not know a tenth of it.
ENV LD_LIBRARY_PATH=/opt/rocm/lib \
    TENSORFOLD_MEMORY_RESERVE_GIB=12.5 \
    EDGE_NODE_TF_FLAGS="--prompt-cache-gib 4"
WORKDIR /workspace
ARG TF_REF
ARG HIP_ARCH
ARG FLEET_PATCHES
RUN : "${FLEET_PATCHES:?}"
LABEL tf.ref=${TF_REF} tf.hip.arch=${HIP_ARCH} tf.fleet.patches=${FLEET_PATCHES}

# TARGET qwen4nv12: Qwen4 35B-A3B NVFP4 on one GB10. TensorFold v1.4.1 refuses this model on CUDA, so the engine is the
# drowzeys recipe's v1.2 release binary (upstream c05d9ff3 + the recipe's nine patches), never compiled here. The bundle
# is fetched and held to the pin's sha256 (ADD --checksum, then sha256sum) and to its own SHA256SUMS.txt in a stage on
# the BUILD host's platform; the arm64 image only copies, so it builds on any box with Docker, never on the GB10s.
FROM --platform=$BUILDPLATFORM ${BASE} AS qwen4nv12_fetch
ARG BUNDLE_URL
ARG BUNDLE_SHA256
# Before the ADD that uses them: an unset pin is refused here by name, not as a malformed ADD.
RUN : "${BUNDLE_URL:?}" "${BUNDLE_SHA256:?}"
ADD --checksum=sha256:${BUNDLE_SHA256} ${BUNDLE_URL} /tmp/bundle.tar.gz
RUN echo "${BUNDLE_SHA256}  /tmp/bundle.tar.gz" | sha256sum -c - && \
    mkdir /opt/tf && tar -xzf /tmp/bundle.tar.gz -C /opt/tf --strip-components=1 && \
    cd /opt/tf && sha256sum --quiet -c SHA256SUMS.txt && test -x bin/tensorfold-native && rm /tmp/bundle.tar.gz
# The bundle's licences (Apache-2.0 TensorFold + the recipe's patches, and the third-party files it names) go where every
# TensorFold image keeps them (NOTICE beside this Dockerfile): a bundle without them is refused here.
RUN cd /opt/tf && test -e LICENSE && test -e LICENSES && test -e NOTICE && test -e THIRD_PARTY_NOTICES.md && \
    mkdir /opt/doc && cp -a LICENSE LICENSES NOTICE THIRD_PARTY_NOTICES.md /opt/doc/

FROM ${BASE} AS qwen4nv12
COPY --from=qwen4nv12_fetch /opt/tf /opt/tensorfold/native
COPY --from=qwen4nv12_fetch /opt/doc /opt/tensorfold/share/doc/tensorfold
# `tensorfold` (the name the node's entrypoint runs, node-engine.tensorfold.yml) is the overlay wrapper: see the script.
COPY --chmod=0755 qwen4nv12-serve.sh /opt/tensorfold/native/bin/tensorfold
# EDGE_NODE_TF_FLAGS, the image's own serve defaults (the node's entrypoint word-splits it): no prompt cache — the
# engine's default fills up to 16 GiB sized from what is free at start, memory the fleet's fit never counted; the
# measurement (library/measurements.json qwen4-35b-a3b-tensorfold-nvfp4) ran with it off, as the recipe measured it.
ENV PATH=/opt/tensorfold/native/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    EDGE_NODE_TF_FLAGS="--prompt-cache-gib 0"
WORKDIR /workspace
ARG TF_REF
ARG RECIPE_REF
ARG FLEET_PATCHES
LABEL tf.ref=${TF_REF} tf.recipe.ref=${RECIPE_REF} tf.fleet.patches=${FLEET_PATCHES}

FROM ${BASE} AS mia27b
ARG TF_REF
ARG RECIPE_REF
ARG PATCHES_HASH
ARG FLEET_PATCHES
LABEL tf.ref=${TF_REF} tf.recipe.ref=${RECIPE_REF} tf.patches=${PATCHES_HASH} tf.fleet.patches=${FLEET_PATCHES}

FROM ${BASE}
COPY --from=build /opt/tf-fleet/native /opt/tensorfold/native
COPY --from=build /opt/tf-fleet/fatbin /opt/tensorfold/fatbin
COPY --from=build /opt/fleet-patches /opt/fleet-patches
ARG FLEET_PATCHES
LABEL tf.fleet.patches=${FLEET_PATCHES}
