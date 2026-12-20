"""The fleet's TensorFold image (deploy/images/tensorfold, built by deploy/tensorfold/image/build.sh): the mia-ai image with tensorfold-native rebuilt from the same
tree plus the fleet's patches, gated by TensorFold's own server unit tests, built on the boxes the operator names.

Claude Code (beta mid-conversation-system-2026-04-07) sends its reminders as a trailing `role: system` message; the
mia-ai image's native server answered every such turn 400 "the model's chat template does not support mid-conversation
system messages" (2026-10-29), because Qwen3.8's template renders no later system message.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_engine_images import stages

REPO = Path(__file__).resolve().parents[2]
IMAGE = REPO / "deploy" / "images" / "tensorfold"
PIN = IMAGE / "native.nvidia-sm121.env"
INKLING_PIN = IMAGE / "inkling2.nvidia-sm121.env"
FLASHNEXT_PIN = IMAGE / "flashnext1.nvidia-sm121.env"
ENTRY = REPO / "deploy" / "tensorfold" / "image" / "build.sh"


class TensorFoldImage(unittest.TestCase):
    def test_the_fleet_patch_series_is_the_late_system_merge_then_the_work_counters(self):
        self.assertEqual(sorted(p.name for p in IMAGE.glob("*.patch")),
                         ["0013-anthropic-merge-late-system.patch", "0014-work-counters.patch"])
        patch = (IMAGE / "0013-anthropic-merge-late-system.patch").read_text()
        # the refusal leaves the route, and the translator takes the template's late-system role
        self.assertIn('-            return sendError(conn, a, "the model\'s chat template does not support mid-conversation '
                      'system messages", 400);', patch)
        self.assertIn("+pub fn translate(cx: *Cx, body: Value, count: bool, late_system: []const u8)", patch)

    def test_the_work_counters_reach_metrics_from_the_lane_core_and_the_engine(self):
        """0014: the #pair COMPUTE / PREFILL tiles had no source — TensorFold published no pass or computed-prompt
        counter (2026-10-29). The lane core's backend is wrapped in a counter (decode passes, verified rows, the last
        pass's context, busy seconds) and the Flash-Next engine counts its own prompt chunks; /metrics renders both."""
        patch = (IMAGE / "0014-work-counters.patch").read_text()
        self.assertIn("+pub const Counting = struct {", patch)                       # core/lanes/counting.zig
        self.assertIn("+        prompt_work: ?*const fn (ptr: *anyopaque) PromptWork = null,", patch)
        self.assertIn("+    h.core = lanes.Engine.init(gpa, &h.cfg, h.counting.backend(), h.clock.clock());", patch)
        self.assertIn("+            e.notePromptChunk(R);", patch)                    # cuda_engine: each committed chunk
        self.assertIn("+            .prompt_work = if (v.prompt_work != null) promptWorkFn else null,", patch)  # mirror
        for family in ("decode_passes_total", "prompt_passes_total", "prompt_tokens_computed_total",
                       "prompt_tokens_cached_total", "decode_context_tokens", "verify_width", "busy_seconds_total",
                       "request_prefill_computed_tokens_total"):
            self.assertIn(f'"{family}"', patch)

    def test_the_lane_core_tests_gate_the_build_too(self):
        dockerfile = (IMAGE / "Dockerfile").read_text()
        gate = dockerfile.index("zig/src/core/lanes/lanes.zig")
        self.assertLess(dockerfile.index("/opt/fleet-patches/*.patch"), gate)
        self.assertLess(gate, dockerfile.index("zig build"))

    def test_the_server_unit_tests_gate_the_build_after_every_patch(self):
        dockerfile = (IMAGE / "Dockerfile").read_text()
        gate = dockerfile.index("zig/tests/server/zig_test.sh")
        self.assertLess(dockerfile.index("/opt/fleet-patches/*.patch"), gate)
        self.assertLess(gate, dockerfile.index("zig build"))

    def test_the_build_pins_the_tree_the_base_was_built_from(self):
        build = PIN.read_text()
        for pin in ("TF_REF=db281878ddb836fd0df510d8771ecb7e0fe47d26",
                    "RECIPE_REF=be3ed857ab1055ca47b36134d22691f00f2bb94a",   # image_hash f3e1300f4f62 = BASE's tf.patches
                    "BASE=ghcr.io/miaai-lab/qwen3.8-flash-dual-dgx-sparks-tensorfold@sha256:"
                    "e188128ddabdc67ac02c05781f5c0c6b348db5f050cac297861d82b7f086e18c",
                    "ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8"):
            self.assertIn(pin, build)

    def test_the_tag_is_the_image_matrixs_native_build(self):
        self.assertIn('images/build.sh" tensorfold native nvidia-sm121', ENTRY.read_text())
        self.assertIn("PLATFORM=linux/arm64", PIN.read_text().splitlines())
        r = subprocess.run(["bash", "deploy/images/image-tag.sh", "tensorfold", "native", "nvidia-sm121", "linux/arm64"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "tensorfold-qwen38fn:zig-db28187-f3e1300f4f62-fleet.2"))

    def test_the_inkling2_build_pins_the_recipes_c4_tree_and_nvcr_base(self):
        """Inkling 2 Mini (MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold): TensorFold's C4 head — PR #4441,
        jschmied/TensorFold at dc2ca8a, reachable as refs/pull/4441/head — plus the recipe's 50 patches at its v3.5,
        on the recipe's nvcr PyTorch base pinned by digest (its arm64 manifest 7531d90b under this index)."""
        build = INKLING_PIN.read_text()
        for pin in ("TF_REPO=https://github.com/jschmied/TensorFold.git",
                    "TF_REF=dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568",
                    "RECIPE_REPO=https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold.git",
                    "RECIPE_REF=3c1c460cc9e0d1aeee97060f99c76ea45c8de92d",
                    "BASE=nvcr.io/nvidia/pytorch@sha256:"
                    "2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c",
                    "XGRAMMAR_TAG=v0.2.8",
                    "XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa",
                    "NATIVE_FP_DECODE=1",
                    "PATCHES_HASH=1cc8894236e5",          # the recipe's own image_hash at RECIPE_REF
                    "TARGET=inkling2",
                    # the decoder tarballs, held to a checksum like the Zig: these .so
                    # files decode every JPEG/WebP an HTTP client sends the vision models
                    "JPEG_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022",
                    "WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564"):
            self.assertIn(pin, build)

    def test_the_decoder_tarballs_are_hash_checked_before_they_are_compiled(self):
        """The two decoders are curl'd from a mutable release URL (a GitHub release asset, a GCS object) and their
        .so files ship into the served image as the JPEG/WebP path of the vision engines — an upstream asset swap
        is a silent backdoor on exactly that attack surface. Both are `sha256sum -c`'d before cmake, the Zig pattern
       ."""
        S = stages(IMAGE / "Dockerfile")
        codecs = " ".join(S["inkling_codecs"])
        for arg in ("JPEG_SHA256", "WEBP_SHA256"):
            self.assertIn(f"ARG {arg}", codecs)
            self.assertIn(f'echo "${{{arg}}} /tmp', codecs)          # the Zig's hold: echo "$SHA file" | sha256sum -c -
        self.assertEqual(codecs.count("sha256sum -c -"), 2)

    def test_the_inkling2_stages_build_the_recipes_tree_not_the_fleet_patches(self):
        """The C4 tree is another TensorFold lineage: the fleet's 0013/0014 were made against the flash-next tree and
        do not apply to it (git apply --check on the recipe-patched tree). It needs no 0013 (next test); its /metrics
        publishes no pass counters yet — the COMPUTE-tile counters are a porting follow-up, not this image."""
        S = stages(IMAGE / "Dockerfile")
        self.assertIn("inkling_codecs", S)
        self.assertIn("inkling_build", S)
        self.assertIn("inkling2", S)
        build = " ".join(S["inkling_build"])
        self.assertIn("/recipe/patches", build)                      # the recipe's 50 patches, checked then applied
        self.assertIn("-Dnative-fp-decode", build)                   # the FP4/FP8 kernels' native cvt decode (sm_121a)
        self.assertIn("fatbins native", build)                       # the kernels embed in the binary; no `install`
        self.assertIn("libtfgrammar.so", build)                      # xgrammar: structured output, required tool calls
        self.assertNotIn("fleet-patches", build, "0013/0014 do not apply to this tree")
        # the pin is held to the checkout: the build asks the recipe's OWN image_hash() what it is
        self.assertIn("image_hash", build)
        self.assertIn('= "${PATCHES_HASH', build)
        codecs = " ".join(S["inkling_codecs"])
        self.assertIn("libjpeg-turbo-3.1.4.1", codecs)               # the image inputs' pinned decoders
        self.assertIn("libwebp-1.6.0", codecs)

    def test_the_inkling2_stage_says_which_system_messages_the_c4_translator_takes(self):
        """Run 2026-12-01 in the tree's own server harness: a system message after a user turn (a tool result included)
        that ends the conversation or precedes an assistant turn is answered 200; `user system user`, `assistant
        system` and a leading `system` are 400. The wording before said Claude Code's turn was a 400; it is not."""
        text = " ".join((IMAGE / "Dockerfile").read_text().replace("\n#", " ").split())
        self.assertIn("It needs no 0013", text)
        self.assertIn("must follow a user turn and precede an assistant or end", text)   # the tree's own refusal text
        self.assertNotIn("until 0013's merge is ported", text + INKLING_PIN.read_text())
        self.assertIn("0013 is not needed", INKLING_PIN.read_text())

    def test_the_inkling2_build_runs_the_late_system_shapes_before_it_builds(self):
        """What the stage says of system messages is a build gate: the shapes' own test, applied to a COPY of the tree
        (the shipped one stays the recipe's) and run by its Zig before the binary is built."""
        build = " ".join(stages(IMAGE / "Dockerfile")["inkling_build"])
        self.assertIn("inkling2-late-system-test.diff", build)
        gate = build.index("zig build test-fleet-late-system")
        self.assertLess(gate, build.index("fatbins native"))
        self.assertIn("cp -a /tensorfold /late-system", build)
        diff = (IMAGE / "inkling2-late-system-test.diff").read_text()
        self.assertEqual((diff.count("+        .{ .status = 200,"), diff.count("+        .{ .status = 400,")), (5, 3))
        self.assertEqual([x for x in diff.splitlines() if x.startswith("-") and not x.startswith("---")], [])

    def test_the_inkling2_build_runs_the_trees_own_tool_reference_tests(self):
        """Claude Code's ToolSearch answers with `tool_reference` blocks; an engine that refuses them 400s every later
        turn of that session (generation 394, 2026-12-01). The tree's own tests of them are part of the same gate."""
        diff = (IMAGE / "inkling2-late-system-test.diff").read_text()
        self.assertIn('.filters = &.{ "fleet late system:", "deferred tools:" }', diff)

    def test_the_builds_refuse_gits_ext_transport(self):
        """A repo or submodule URL like `ext::sh -c …` makes git exec an arbitrary helper at build time. All
        stages that dial git refuse the ext transport — every URL here is https, so nothing legitimate needs it."""
        dockerfile = (IMAGE / "Dockerfile").read_text()
        self.assertEqual(dockerfile.count("GIT_CONFIG_VALUE_0=never"), 4)   # the native, inkling, flashnext1 and hip141 fetch stages
        self.assertIn("GIT_CONFIG_KEY_0=protocol.ext.allow", dockerfile)

    def test_the_inkling2_image_carries_its_own_serve_dialect_for_the_node(self):
        """The node's compose override word-splits EDGE_NODE_TF_FLAGS (deploy/standalone/node-engine.tensorfold.yml):
        this tree takes `--kv-cache fp8` as a SERVE FLAG, not the native image's TENSORFOLD_KV_DTYPE env, and the
        recipe's measured default is thinking on. The node entrypoint names `tensorfold`, so both names are on PATH."""
        S = " ".join(stages(IMAGE / "Dockerfile")["inkling2"])
        self.assertIn('EDGE_NODE_TF_FLAGS=--thinking --kv-cache fp8', S.replace('"', ""))
        self.assertIn("/usr/local/bin/tensorfold", S)
        self.assertIn("TF_INKLING2_ATTN_FP8=1", S)                   # the recipe's measured kernel defaults
        self.assertIn("TF_INKLING2_PREFILL_TC=1", S)
        self.assertIn("TENSORFOLD_MEMORY_RESERVE_GIB=9", S)
        self.assertIn("tf.patches=", S)                              # PATCHES_HASH as the recipe's own label
        self.assertIn("tf.fleet.patches=", S)                        # and the fleet's: none here

    def test_the_flashnext1_build_pins_the_recipes_tree_patches_and_hash(self):
        """Qwen3.8 Flash Next on one DGX Spark (MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold): TensorFold v1.2.7
        plus the recipe's 13 patches at its head 4238157b; PATCHES_HASH is the recipe's own image_hash() there."""
        pin = dict(ln.split("=", 1) for ln in FLASHNEXT_PIN.read_text().splitlines() if ln and not ln.startswith("#"))
        self.assertEqual(pin["TARGET"], "flashnext1")
        self.assertEqual(pin["TF_REF"], "93a2e93ecebff8aa52b88e58c5dd222516e69c5f")        # refs/tags/v1.2.7^{}
        self.assertEqual(pin["RECIPE_REF"], "4238157bcddc62d38cdab876be2eea94c8cca8aa")
        self.assertEqual(pin["PATCHES_HASH"], "2d53e041c157")
        self.assertEqual(pin["TF_RELEASE_VERSION"], "1.2.7")
        self.assertEqual(pin["BASE"], dict(ln.split("=", 1) for ln in INKLING_PIN.read_text().splitlines()
                                           if ln and not ln.startswith("#"))["BASE"], "the recipe's base, as inkling2's")
        self.assertNotIn("BASE_ID", pin, "pulled by digest: nothing pre-loaded")
        self.assertEqual(pin["FLEET_PATCHES"], "none")

    def test_the_flashnext1_stages_reuse_the_codecs_and_hold_the_pin_to_the_recipes_hash(self):
        S = stages(IMAGE / "Dockerfile")
        self.assertIn("flashnext1_build", S)
        build = " ".join(S["flashnext1_build"])
        self.assertIn("/recipe/patches", build)
        self.assertIn("image_hash", build)
        self.assertIn('= "${PATCHES_HASH', build)
        self.assertIn("fatbins native", build)
        self.assertNotIn("video", build.replace("without `video`", ""), "no FFmpeg, no libtfvideo: VIDEO is off in the recipe")
        self.assertIn("sha256sum -c -", build)                       # the Zig and the grammar archive are checksum-held
        self.assertIn("libtfgrammar.so", build)
        final = " ".join(S["flashnext1"])
        self.assertIn("COPY --from=inkling_codecs /opt/codecs/lib/", final, "one decoder stage, not a copy of it")
        self.assertEqual([k for k in S if "codecs" in k], ["inkling_codecs"])
        self.assertIn("EDGE_NODE_TF_FLAGS=--thinking --kv-cache fp8", final.replace('"', "").replace("\\ ", ""))
        self.assertIn("TF_FLASHNEXT_CHUNK=3072", final)
        # The engine takes a request's image limits as flags only: the recipe's start.sh turns its own variables of these
        # names into them, and as environment they would be ignored (the engine's defaults are 4 images, 4,096 tokens).
        self.assertIn("--vision-max-images 50 --vision-image-tokens 16384", final)
        for unread in ("TENSORFOLD_MAX_IMAGES", "TENSORFOLD_IMAGE_TOKENS", "TENSORFOLD_VISION_WORKSPACE_MIB"):
            self.assertNotIn(unread, final, "no code of the pinned engine reads it")
        self.assertIn("/usr/local/bin/tensorfold ", final + " ")
        self.assertIn("tf.patches=", final)

    def test_the_flashnext1_image_names_its_prompt_cache_because_the_engine_would_size_it_from_free_memory(self):
        """The engine's prompt cache takes whatever memory is free above its reserve (a cap, not a reservation: the
        recipe's README), memory the fleet's fit never counts. The image states the 1.7 GiB cache that ran in its serve flags, with
        its reason beside it, and the tag moved with the content (-fleet.1 had no such flag)."""
        text = (IMAGE / "Dockerfile").read_text()
        final = " ".join(stages(IMAGE / "Dockerfile")["flashnext1"])
        self.assertIn(" --prompt-cache-gib 1.7\"", final.replace("\\ ", ""))
        self.assertIn("that is memory the fleet's fit never counts", " ".join(text.replace("\n#", " ").split()))
        r = subprocess.run(["bash", "deploy/images/image-tag.sh", "tensorfold", "flashnext1", "nvidia-sm121", "linux/arm64"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertTrue(r.stdout.strip().endswith("-fleet.2"), r.stdout)

    def test_the_flashnext1_measurement_counts_the_prompt_cache_the_image_names(self):
        """Stated once in the image, read back where it is counted (as the hip141 stage's): the engine_memory of the
        measured model says it was taken with that cache."""
        image = " ".join(stages(IMAGE / "Dockerfile")["flashnext1"])
        cache = re.search(r"--prompt-cache-gib ([\d.]+)\"", image.replace("\\ ", "")).group(1)
        measured = json.loads((REPO / "lb/vllm_lb/library/measurements.json").read_text())["measurements"]
        entry = next((m for m in measured if m["model"] == "qwen3.8-flash-next-fp4-abliterated-tensorfold"), None)
        self.assertIsNotNone(entry, "no engine_memory for the Flash Next one-box model: every Start of it is refused")
        source = entry["engine_memory"]["source"]
        self.assertIn(f"--prompt-cache-gib {cache}", source)
        self.assertIn(f"the {cache} GiB prompt cache", source)

    def test_the_flashnext1_startup_reserve_is_the_one_the_image_sets_and_the_one_that_ran(self):
        """The engine checks TENSORFOLD_MEMORY_RESERVE_GIB only at start and nothing re-checks free memory when a stream
        is opened; memory outside the engine's count took the box 1.6 GiB under the reserve in the one measured run. The
        image's ENV and the image matrix's startup_reserve (what the fleet's fit holds beside the pool) are ONE figure,
        the 17 GiB the guard floor + margin + that 1.6 GiB ask for (the run used 14), not the publisher's 9 (inkling2
        keeps its own 9)."""
        final = " ".join(stages(IMAGE / "Dockerfile")["flashnext1"])
        env = re.search(r"TENSORFOLD_MEMORY_RESERVE_GIB=(\S+)", final).group(1)
        matrix = (REPO / "lb/vllm_lb/library/images/tensorfold.yml").read_text()
        row = next(ln for ln in matrix.splitlines() if ln.startswith("  flashnext1: {"))
        self.assertEqual(re.search(r"startup_reserve: \{value: ([^,]+),", row).group(1), env)
        self.assertEqual(env, "17")
        self.assertIn("publisher's own is 9", row)
        inkling = " ".join(stages(IMAGE / "Dockerfile")["inkling2"])
        self.assertIn("TENSORFOLD_MEMORY_RESERVE_GIB=9", inkling)

    def test_the_flashnext1_tag_is_the_image_matrixs_flashnext1_build(self):
        r = subprocess.run(["bash", "deploy/images/image-tag.sh", "tensorfold", "flashnext1", "nvidia-sm121", "linux/arm64"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "tensorfold-flashnext1:v1.2.7-93a2e93-2d53e041c157-fleet.2"))

    def test_the_native_build_is_still_the_default_stage(self):
        """The native pin names no TARGET, so the Dockerfile's LAST stage must stay the native image."""
        S = stages(IMAGE / "Dockerfile")
        last = list(S)[-1]
        self.assertIn("COPY --from=build /opt/tf-fleet/native", " ".join(S[last]))
        self.assertNotIn("inkling", last.lower())

    def test_the_inkling2_tag_is_the_image_matrixs_inkling2_build(self):
        r = subprocess.run(["bash", "deploy/images/image-tag.sh", "tensorfold", "inkling2", "nvidia-sm121", "linux/arm64"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()),
                         (0, "tensorfold-inkling2:c4-dc2ca8a-1cc8894236e5-fleet.1"))

    def test_the_mia27b_build_is_the_measured_image_by_digest_with_its_tree_pinned(self):
        """The 27B's engine memory was measured on the recipe's published image (library/measurements.json, 2026-12-01):
        the pin names exactly that image by registry digest, and the tree and patch set it was built from."""
        pin = dict(line.split("=", 1) for line in (IMAGE / "mia27b.nvidia-sm121.env").read_text().splitlines()
                   if line and not line.startswith("#"))
        self.assertEqual(pin["TARGET"], "mia27b")
        self.assertEqual(pin["BASE"], "ghcr.io/miaai-lab/qwen3.8-27b-dgx-spark-tensorfold@sha256:"
                                      "043d192b9e1725f55c5439fc9672055de891433e5b31448ed8963918e3c460e9")
        self.assertEqual(pin["TF_REF"], "c4646171139ee8a3c38103eaa1699dad226ec12b")          # v0.6.0
        self.assertEqual(pin["RECIPE_REF"], "c11ff138871cf43d12898d79dbfa4dc952d17ca4")      # the recipe at c11ff13
        self.assertEqual(pin["PATCHES_HASH"], "fb91a0019fdc")                               # the published tag's suffix
        measured = json.loads((REPO / "lb/vllm_lb/library/measurements.json").read_text())["measurements"]
        source = next(m for m in measured if m["model"] == "qwen3.8-27b-tensorfold-nvfp4")["engine_memory"]["source"]
        self.assertIn(f"v0.6.0-{pin['PATCHES_HASH']}", source)
        r = subprocess.run(["bash", "deploy/images/build.sh", "tensorfold", "mia27b", "nvidia-sm121", "pin"], cwd=REPO,
                           capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "complete"), r.stderr)

    def test_the_mia27b_stage_labels_the_published_image_and_runs_nothing(self):
        S = stages(IMAGE / "Dockerfile")["mia27b"]
        self.assertFalse([i for i in S if i.startswith("RUN")], S)
        self.assertFalse([i for i in S if i.startswith(("COPY", "ADD"))], S)
        self.assertIn("tf.patches=${PATCHES_HASH}", " ".join(S))

    def test_the_mia27b_tag_is_the_image_matrixs_mia27b_build(self):
        r = subprocess.run(["bash", "deploy/images/image-tag.sh", "tensorfold", "mia27b", "nvidia-sm121", "linux/arm64"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "tensorfold-mia27b:v0.6.0-fb91a0019fdc-fleet.1"))

    def test_the_hip141_build_checks_every_download_against_its_pin(self):
        """The HIP build fetches three things over the network — Zig, the TensorFold tree, the release archive (for
        libtfgrammar) — and holds each to the pin before it is used: the tarball's sha256, the commit itself, the
        archive's sha256 and then the archive's own SHA256SUMS."""
        run = " ".join(stages(IMAGE / "Dockerfile")["hip141_build"])
        self.assertIn('echo "${ZIG_SHA256} /tmp/zig.tar.xz" | sha256sum -c -', run)
        self.assertIn('test "$(git rev-parse HEAD)" = "${TF_REF}"', run)
        self.assertIn('echo "${TF_ARCHIVE_SHA256} /tmp/$a" | sha256sum -c -', run)
        self.assertIn("sha256sum --quiet -c SHA256SUMS", run)
        self.assertIn('-Dhip-arch="${HIP_ARCH}"', run)

    def test_the_hip141_image_finds_the_rocm_runtime_and_keeps_what_the_fleet_counts(self):
        """The engine dlopens libamdhip64.so by bare name and the ROCm base puts /opt/rocm/lib on no loader path: without
        LD_LIBRARY_PATH every start refuses 'HIP device 0 is not a GPU this engine supports' (2026-12-08). The reserve it
        keeps free is the image matrix's startup_reserve (the fleet's fit holds it beside the pool), and the prompt cache
        it may fill is the one the measurement counted — each stated once, here, and read back where it is counted."""
        image = " ".join(stages(IMAGE / "Dockerfile")["hip141"])
        self.assertRegex(image, r"\bLD_LIBRARY_PATH=/opt/rocm/lib\s")
        reserve = re.search(r"TENSORFOLD_MEMORY_RESERVE_GIB=(\S+)", image).group(1)
        matrix = (REPO / "lb/vllm_lb/library/images/tensorfold.yml").read_text()
        hip = next(ln for ln in matrix.splitlines() if ln.startswith("  hip141: {"))
        self.assertEqual(re.search(r"startup_reserve: \{value: ([^,]+),", hip).group(1), reserve)
        cache = re.search(r'EDGE_NODE_TF_FLAGS="--prompt-cache-gib (\d+)"', image).group(1)
        measured = json.loads((REPO / "lb/vllm_lb/library/measurements.json").read_text())["measurements"]
        source = next(m for m in measured if m["model"] == "qwen4-35b-a3b-tensorfold-mlx")["engine_memory"]["source"]
        self.assertIn(f"--prompt-cache-gib {cache}", source)
        self.assertIn(f"the {cache} GiB prompt cache", source)

    def test_the_hip141_tag_is_the_image_matrixs_hip141_build(self):
        r = subprocess.run(["bash", "deploy/images/image-tag.sh", "tensorfold", "hip141", "amd-gfx1151", "linux/amd64"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "tensorfold-hip141:v1.4.1-gfx1151-fleet.1"))

    def test_the_qwen4nv12_tag_is_the_image_matrixs_qwen4nv12_build(self):
        r = subprocess.run(["bash", "deploy/images/image-tag.sh", "tensorfold", "qwen4nv12", "nvidia-sm121", "linux/arm64"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "tensorfold-qwen4nv12:c05d9ff3-v1.2-fleet.1"))

    def test_the_qwen4nv12_image_is_the_release_bundle_checked_on_the_build_host_and_runs_no_step(self):
        """The GB10 image is the recipe's release bundle, never a compile: fetched and held to the pin's sha256 and then
        to the bundle's own SHA256SUMS.txt in a stage on the BUILD host's platform, and copied into the arm64 image,
        which runs no step itself — so it builds on any box with Docker, never on the boxes it serves (no emulation)."""
        st = stages(IMAGE / "Dockerfile")
        fetch = " ".join(st["qwen4nv12_fetch"])
        # the pin is checked by name BEFORE the ADD that uses it
        self.assertLess(fetch.index('RUN : "${BUNDLE_URL:?}" "${BUNDLE_SHA256:?}"'), fetch.index("ADD --checksum"))
        self.assertIn("ADD --checksum=sha256:${BUNDLE_SHA256} ${BUNDLE_URL}", fetch)
        self.assertIn('echo "${BUNDLE_SHA256} /tmp/bundle.tar.gz" | sha256sum -c -', fetch)
        self.assertIn("sha256sum --quiet -c SHA256SUMS.txt", fetch)
        self.assertIn("test -x bin/tensorfold-native", fetch)   # the bundle holds the engine the wrapper execs
        self.assertRegex((IMAGE / "Dockerfile").read_text(), r"FROM --platform=\$BUILDPLATFORM \S+ AS qwen4nv12_fetch")
        image = st["qwen4nv12"]
        self.assertFalse([i for i in image if i.startswith("RUN")], image)
        joined = " ".join(image)
        self.assertIn("COPY --from=qwen4nv12_fetch /opt/tf /opt/tensorfold/native", joined)
        self.assertIn("COPY --chmod=0755 qwen4nv12-serve.sh /opt/tensorfold/native/bin/tensorfold", joined)
        # The prompt cache the measurement ran with (off) is the image's default, stated once here and read back.
        cache = re.search(r'EDGE_NODE_TF_FLAGS="--prompt-cache-gib (\d+)"', joined).group(1)
        measured = json.loads((REPO / "lb/vllm_lb/library/measurements.json").read_text())["measurements"]
        source = next(m for m in measured if m["model"] == "qwen4-35b-a3b-tensorfold-nvfp4")["engine_memory"]["source"]
        self.assertIn(f"--prompt-cache-gib {cache}", source)

    def test_the_qwen4nv12_image_ships_the_bundles_licences_where_every_tensorfold_image_does(self):
        """The bundle is third-party Apache-2.0 code (TensorFold + the recipe's patches) with its own LICENSE, LICENSES/,
        NOTICE and THIRD_PARTY_NOTICES.md: the fetch stage refuses a bundle without them and the image carries them under
        /opt/tensorfold/share/doc/tensorfold, the path deploy/images/tensorfold/NOTICE names for every build."""
        st = stages(IMAGE / "Dockerfile")
        fetch = " ".join(st["qwen4nv12_fetch"])
        for name in ("LICENSE", "LICENSES", "NOTICE", "THIRD_PARTY_NOTICES.md"):
            self.assertIn(f"test -e {name}", fetch)
        self.assertIn("COPY --from=qwen4nv12_fetch /opt/doc /opt/tensorfold/share/doc/tensorfold", " ".join(st["qwen4nv12"]))
        notice = (IMAGE / "NOTICE").read_text()
        self.assertIn("drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark", notice)
        self.assertIn("c05d9ff3", notice)
        self.assertRegex(notice, r"qwen4nv12[\s\S]*TensorFold and the recipe's patches are licensed under the Apache "
                                 r"License, Version 2\.0;\s+third-party components in the binary are under their own licences")

    def test_the_qwen4nv12_grammar_limit_cites_the_pinned_recipes_own_readme(self):
        """The bundle has no grammar library, so `tool_choice: required` and structured output answer 400. The build's
        source cites where that is stated: the upstream recipe's README at the pinned RECIPE_REF (section Limits) and
        the model row. It once named a "Known limits" section of the generated README, which has none."""
        pin = dict(l.split("=", 1) for l in (IMAGE / "qwen4nv12.nvidia-sm121.env").read_text().splitlines()
                   if "=" in l and not l.startswith("#"))
        lib = (REPO / "lb/vllm_lb/library/images/tensorfold.yml").read_text()
        row = next(l for l in lib.splitlines() if l.strip().startswith("qwen4nv12: {source:"))
        self.assertIn(f"README at {pin['RECIPE_REF'][:8]}, section Limits", row)
        self.assertIn("library/models.json chat.source", row)
        self.assertNotIn("Known limits", row)

    def _serve(self, tmp: Path, *argv: str) -> tuple[subprocess.CompletedProcess, Path]:
        """qwen4nv12-serve.sh run with a stand-in `tensorfold-native` that prints its argv and the overlay it was given."""
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "tensorfold-native"
        fake.write_text('#!/bin/sh\necho "argv: $*"\n[ "$1" = serve ] && ls -l "$2" | sed 1d | awk \'{print $9, $11}\'\nexit 0\n')
        fake.chmod(0o755)
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}
        r = subprocess.run(["sh", str(IMAGE / "qwen4nv12-serve.sh"), *argv], env=env, capture_output=True, text=True)
        return r, bin_dir

    def test_the_qwen4nv12_serve_lays_tokenizer_compat_over_the_checkpoint_root(self):
        """Qwen4 ships its Hugging Face tokenizer.json in tokenizer-compat/ and the engine reads one at the root: the
        image's `tensorfold serve` serves links to the root's files with tokenizer-compat's laid over them, and passes
        every other argument through unchanged. The checkpoint itself is only read."""
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "ck"
            (ck / "tokenizer-compat").mkdir(parents=True)
            for f in ("config.json", "model.safetensors", "tokenizer_config.json"):
                (ck / f).write_text("root")
            for f in ("tokenizer.json", "tokenizer_config.json"):
                (ck / "tokenizer-compat" / f).write_text("compat")
            before = sorted(str(p) for p in ck.rglob("*"))
            r, _ = self._serve(Path(tmp), "serve", str(ck), "--context", "65536", "--backend", "cuda")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("argv: serve /tmp/tensorfold-serve --context 65536 --backend cuda", r.stdout)
            links = dict(ln.split(" ", 1) for ln in r.stdout.splitlines()[1:])
            self.assertEqual(links, {"config.json": f"{ck}/config.json",
                                     "model.safetensors": f"{ck}/model.safetensors",
                                     "tokenizer.json": f"{ck}/tokenizer-compat/tokenizer.json",
                                     "tokenizer_config.json": f"{ck}/tokenizer-compat/tokenizer_config.json"})
            self.assertEqual(sorted(str(p) for p in ck.rglob("*")), before)

    def test_a_restarted_qwen4nv12_serve_builds_its_overlay_afresh(self):
        """A container restarted under `restart: unless-stopped` keeps its /tmp: the second start's overlay holds the
        checkpoint it is given NOW, never a link left from the first start."""
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "ck"
            (ck / "tokenizer-compat").mkdir(parents=True)
            (ck / "config.json").write_text("root")
            (ck / "old.safetensors").write_text("root")
            (ck / "tokenizer-compat" / "tokenizer.json").write_text("compat")
            first, _ = self._serve(Path(tmp), "serve", str(ck))
            self.assertIn("old.safetensors", first.stdout)
            (ck / "old.safetensors").unlink()
            (ck / "new.safetensors").write_text("root")
            r = subprocess.run(["sh", str(IMAGE / "qwen4nv12-serve.sh"), "serve", str(ck)],
                               env={"PATH": f"{Path(tmp) / 'bin'}:/usr/bin:/bin"}, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            names = {ln.split(" ", 1)[0] for ln in r.stdout.splitlines()[1:]}
            self.assertEqual(names, {"config.json", "new.safetensors", "tokenizer.json"})

    def test_the_qwen4nv12_serve_refuses_a_checkpoint_with_no_tokenizer_compat_and_passes_other_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "ck"
            ck.mkdir()
            r, _ = self._serve(Path(tmp), "serve", str(ck))
            self.assertEqual(r.returncode, 1)
            self.assertIn(f"{ck} has no tokenizer-compat/ folder", r.stderr)
            self.assertNotIn("argv:", r.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            r, _ = self._serve(Path(tmp), "--version")
            self.assertEqual((r.returncode, r.stdout.strip()), (0, "argv: --version"))

    def test_it_takes_no_default_box_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "ssh.log"
            fake = Path(tmp) / "ssh"
            fake.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
            fake.chmod(0o755)
            r = subprocess.run(["bash", str(ENTRY)], capture_output=True, text=True,
                               env={"PATH": f"{tmp}:{os.environ['PATH']}"})
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("usage:", r.stderr)
            self.assertFalse(log.exists(), "no box dialled")


if __name__ == "__main__":
    unittest.main()
