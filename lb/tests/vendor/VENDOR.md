# lb/tests/vendor/

A COPY of broker_parrot's engine (`queue_workflows`, Apache-2.0, LICENSE beside it), checked in so the CI gate
`lb-broker` (deploy/ci/gates.sh) runs the LB_BROKER_ENABLED=1 tests against a fixed engine with no network fetch.
Only the modules the lb imports and the migration folders are copied. Never edit anything under `broker_parrot/`
here: change broker_parrot and run `deploy/ci/vendor-broker-engine.sh <checkout> <commit>`.

| package | source | pinned |
|---|---|---|
| `queue_workflows` | broker_parrot (a checkout given to deploy/ci/vendor-broker-engine.sh) | `0f912c91641d0ed4b02c4ad846b3e4a6835e7d75` |
