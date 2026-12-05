# vllm-lb — the always-on LB, leasing vLLM from broker_parrot when LB_BROKER_ENABLED=1.
# The engine (queue_workflows) is NOT baked: with the broker on it is bind-mounted read-only
# at /opt/broker_parrot by docker-compose.broker.yml (the same NFS checkout the GB10 boxes'
# box-agents run), so the LB always speaks the schema the fleet is on. Off — the default —
# nothing imports it and /opt/broker_parrot on PYTHONPATH is simply absent. psycopg is the
# engine's one hard dep.
# THE PINS STAGE — an empty placeholder the `pins` build context replaces (see the COPY below). Without it, a build
# that forgot the context would resolve `--from=pins` as an image on Docker Hub and pull whatever is published there.
FROM scratch AS pins
FROM scratch AS standalone
FROM python:3.12-slim
# openssh-client: the cluster loop runs this image's cluster/tp-rank on each GB10 box over SSH.
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/*
# PyYAML is a RUNTIME dependency (since 2026-10-11): what a deployment IS — its fleet file and the hardware-type
# library — is YAML (AGENTS.md: a deployment is configuration, never code), read strictly by vllm_lb/yamlfile.py.
# PINNED: a parser that changes what a configuration MEANS is chosen, never pulled. 6.0.3 is the version this image
# already resolved for the suite (tests/test_search_engines.py reads lb/searxng/settings.yml with it).
RUN pip install --no-cache-dir pyyaml==6.0.3
# ruamel.yaml is a RUNTIME dependency (since 2026-12-03): the gateway WRITES the fleet file (a board change is
# saved to it — operator, 2026-12-03), and that file carries its deployment's history in comments (dates, reasons,
# measured figures). PyYAML drops every comment on a dump; ruamel.yaml's round-trip mode edits the document in place
# and keeps them (vllm_lb/fleet_store.py). It only EDITS: the file is still READ — validated — by yamlfile.py's
# strict PyYAML loader alone, so one parser decides what a configuration means. PINNED for the same reason as PyYAML.
RUN pip install --no-cache-dir ruamel.yaml==0.18.17
# psycopg is the engine's one hard dep. pytest is the SUITE's.
# pytest-xdist: the suite runs on every core (`-n auto`, pytest.ini) — each test's broker DB is its own
# tempfile and every listener binds port 0, so nothing is shared between workers.
RUN pip install --no-cache-dir "psycopg[binary,pool]>=3.1" pytest pytest-xdist
WORKDIR /app
COPY . /app
# THE IMAGE PINS (deploy/images: build.sh and each <engine>/<build>.<accelerator>.env), from the checkout's own directory
# through the named build context `pins` (lb/docker-compose.yml additional_contexts; by hand:
# `docker build --build-context pins=deploy/images lb`). vllm_lb/recipes.py PINS_DIR is lb/../deploy/images, which from
# /app/vllm_lb is /deploy/images: `recipes.unlit` judges a target's pin with build.sh `pin`, the one place the pin
# standard lives — never a copy kept in lb/. A build without the context gets the empty stage above and FAILS on the
# check, naming the flag — no pins, no guess, no pull.
COPY --from=pins . /deploy/images
RUN test -f /deploy/images/build.sh \
    || { echo "lb/Dockerfile: no image pins — build with --build-context pins=<checkout>/deploy/images (lb/docker-compose.yml does)" >&2; exit 1; }
# THE NODE'S FILES (deploy/standalone: up.sh, node*.yml, node-labels.yml, vllm-mfu/), the same way, through the named
# build context `standalone` (by hand: `--build-context standalone=deploy/standalone`). vllm_lb/node_remote.py
# STANDALONE_DIR is lb/../deploy/standalone — /deploy/standalone here: the gateway sends them to a one-box recipe
# server's box over ssh and runs up.sh there. In the image, not mounted at run time: a mount exists only where compose
# runs, so the image the suite is tested in (lb alone, nothing mounted) would lack them. One home; a build without the
# context gets the empty stage and FAILS on the check, naming the flag.
COPY --from=standalone . /deploy/standalone
RUN test -f /deploy/standalone/up.sh \
    || { echo "lb/Dockerfile: no node files — build with --build-context standalone=<checkout>/deploy/standalone (lb/docker-compose.yml does)" >&2; exit 1; }
# THE GATEWAY RUNS build.sh (vllm_lb/provision.py: a recipe's image built on a free head box, saved into its images
# store, loaded from it). build.sh reads the tag from the LB's own image matrix through deploy/images/image-tag.sh,
# which finds it at <checkout>/lb/vllm_lb/library/images — here /lb/vllm_lb, so /lb is the app: the one matrix, read
# where a checkout has it, never a copy.
RUN ln -s /app /lb
# CACHE BUSTING: every build stamps the pages' script and stylesheet references with the files' content
# hash ("/gateway.js?v=<sha256[:12]>"), so a browser — or the vhost in front of the tunnel — that cached
# /gateway.js under the old URL fetches the new build under a new one. The static handler serves by path
# and ignores the query (proxy.py `handle`: `urlsplit(h.path).path`). The operator saw the previous
# build's gateway.js after a deploy despite `Cache-Control: no-cache` on every file (2026-10-01). The
# build FAILS if a stamp did not land, so a renamed reference cannot quietly ship unversioned — per named ref, and
# for any top-level /<name>.js or .css still unstamped on one of the four pages (index, benchmarks, sessions, legacy).
# THE FONTS a skin may name are loaded by skins.css's @font-face rules, not by a page's markup, so they are stamped in
# skins.css first — and only then is skins.css hashed for the pages. A url(fonts/…) left unversioned fails the build.
# (A skin's wallpaper carries its content hash from the server: vllm_lb/skins.py background_url.)
RUN cd /app/vllm_lb/static/fonts \
    && for w in *.woff2; do \
         v=$(sha256sum "$w" | cut -c1-12) \
         && sed -i "s#url(\"fonts/$w\")#url(\"fonts/$w?v=$v\")#g" ../skins.css; \
       done \
    && ! grep -q 'url("fonts/[^"?]*")' ../skins.css
RUN cd /app/vllm_lb/static \
    && for f in access.js server_editor.js clusters.js fleet_board.js fleet_board.css recipe_runner.js recipe_runner.css box_grid.js box_grid.css gateway.js gateway.css layout.js layout.css benchmarks.js benchmarks.css sessions.js sessions.css server-scope.js recorder.js recorder.css observe.js observe.css palette.js skin.js skins.css customize.js customize.css status_delta.js hwextra.js hwextra.css health.js health.css fidelity.js fidelity.css; do \
         v=$(sha256sum "$f" | cut -c1-12) \
         && sed -i "s#\"/$f\"#\"/$f?v=$v\"#g" index.html benchmarks.html sessions.html legacy.html; \
       done \
    && grep -q 'gateway.js?v=' index.html && grep -q 'gateway.css?v=' index.html \
    && grep -q 'clusters.js?v=' index.html \
    && grep -q 'fleet_board.js?v=' index.html && grep -q 'fleet_board.css?v=' index.html \
    && grep -q 'server_editor.js?v=' index.html \
    && grep -q 'box_grid.js?v=' index.html && grep -q 'box_grid.css?v=' index.html \
    && grep -q 'access.js?v=' index.html \
    && grep -q 'recorder.js?v=' index.html && grep -q 'recorder.css?v=' index.html \
    && grep -q 'observe.js?v=' index.html && grep -q 'observe.css?v=' index.html \
    && grep -q 'layout.js?v=' index.html && grep -q 'layout.css?v=' index.html \
    && grep -q 'benchmarks.js?v=' benchmarks.html && grep -q 'benchmarks.css?v=' benchmarks.html \
    && grep -q 'gateway.css?v=' benchmarks.html \
    && grep -q 'fidelity.js?v=' benchmarks.html && grep -q 'fidelity.css?v=' benchmarks.html \
    && grep -q 'sessions.js?v=' sessions.html && grep -q 'sessions.css?v=' sessions.html \
    && grep -q 'gateway.css?v=' sessions.html && grep -q 'benchmarks.css?v=' sessions.html \
    && grep -q 'server-scope.js?v=' benchmarks.html && grep -q 'server-scope.js?v=' sessions.html \
    && grep -q 'status_delta.js?v=' index.html \
    && grep -q 'hwextra.js?v=' index.html && grep -q 'hwextra.css?v=' index.html \
    && grep -q 'health.js?v=' index.html && grep -q 'health.css?v=' index.html \
    && grep -q 'palette.js?v=' index.html && grep -q 'palette.js?v=' benchmarks.html \
    && grep -q 'skin.js?v=' index.html && grep -q 'skins.css?v=' index.html && grep -q 'customize.js?v=' index.html && grep -q 'customize.css?v=' index.html \
    && grep -q 'skin.js?v=' benchmarks.html && grep -q 'skins.css?v=' benchmarks.html && grep -q 'customize.js?v=' benchmarks.html && grep -q 'customize.css?v=' benchmarks.html \
    && grep -q 'skin.js?v=' sessions.html && grep -q 'skins.css?v=' sessions.html && grep -q 'customize.js?v=' sessions.html && grep -q 'customize.css?v=' sessions.html \
    && grep -q 'skin.js?v=' legacy.html && grep -q 'skins.css?v=' legacy.html && grep -q 'customize.js?v=' legacy.html && grep -q 'customize.css?v=' legacy.html \
    && grep -q 'gateway.css?v=' legacy.html && grep -q 'layout.css?v=' legacy.html && grep -q 'recorder.css?v=' legacy.html \
    && grep -q 'observe.css?v=' legacy.html && grep -q 'hwextra.css?v=' legacy.html && grep -q 'recipe_runner.css?v=' legacy.html \
    && grep -q 'server_editor.js?v=' legacy.html && grep -q 'clusters.js?v=' legacy.html \
    && grep -q 'fleet_board.js?v=' legacy.html && grep -q 'recipe_runner.js?v=' legacy.html && grep -q 'palette.js?v=' legacy.html \
    && grep -q 'status_delta.js?v=' legacy.html && grep -q 'gateway.js?v=' legacy.html && grep -q 'recorder.js?v=' legacy.html \
    && grep -q 'observe.js?v=' legacy.html && grep -q 'hwextra.js?v=' legacy.html && grep -q 'access.js?v=' legacy.html \
    && ! grep -qE '(src|href)="/[a-z_-]+\.(js|css)"' index.html benchmarks.html sessions.html legacy.html
ENV PYTHONPATH=/app:/opt/broker_parrot PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8010
CMD ["python", "-m", "vllm_lb"]
