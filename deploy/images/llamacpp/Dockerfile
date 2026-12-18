# The fleet's llama.cpp images, one stage per BUILD (the pin names the build's TARGET). llama.cpp is C++: its project
# publishes one server image per backend, so a stage here adds NOTHING to its BASE — it exists so the pin gets a tag the
# image matrix names and a box's docker holds (deploy/images/build.sh: a stage with no RUN builds on any host), never a
# pull path of its own.
#
# vulkan — ghcr.io/ggml-org/llama.cpp's `server-vulkan` image (llama-server built for Vulkan), pinned by its amd64
# manifest digest. Reaches an AMD iGPU through the node's /dev/dri and /dev/kfd devices (deploy/standalone/node-gpu.rocm.yml).
# The upstream image's ENTRYPOINT is /app/llama-server, with LLAMA_ARG_HOST=0.0.0.0 and LLAMA_ARG_PORT=8080 in its
# environment (deploy/standalone/node-engine.llamacpp.yml passes the node's own port).
#
# A ROCm build is another stage and another pin file (BASE = the project's `server-rocm` digest): the backend is data.
ARG BASE

FROM ${BASE:?pass--build-arg-BASE=the-llama.cpp-server-image-pinned-by-digest} AS vulkan
