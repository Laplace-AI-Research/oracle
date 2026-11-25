# Milestones and agent handoff

Phases 0 through 7 are complete. All 23,408 held-out model episodes replayed, and the six named adapters passed the export checks. Hosted inference was verified. Standalone inference with the exported adapters remains unverified. The private research archive (private archive file `laplace-oracle-private-v1.zip`) contains the terminal records, frozen scorecard, model inventory and run source. Its SHA-256 receipt (private archive file `laplace-oracle-private-v1.sha256.json`) identifies the delivered archive.

| Phase | Implement and retain | Acceptance evidence / next decision |
| --- | --- | --- |
| 0 · Research handoff | Private Git repository, environment and reward contracts, training/evaluation plan, provider evidence | Documentation can be read from main; no model result is claimed |
| 1 · Deterministic CPU episode | Typed public/private records, reset/step, exact enumerator, strict parser, reward breakdown, fake sampler, terminal ledger | Golden examples, zero-budget and failure cases pass offline. Deterministic replay yields identical records. |
| 2 · Benchmark before learning | Family registry, canonical signatures, versioned manifests, paired worlds, exact and greedy solvers, random/prior baselines | Independent brute-force solver agrees on small worlds. No prohibited family/instance overlap. Greedy misses an XOR pair whose combined information is worth its price. |
| 3 · Offline training inputs | Train-only teacher, deterministic SFT builder, renderer fixture, RL datum builder, cost bounds | Reconstruct public observations from demonstrations. Prompt and tool positions have zero loss. Behavior logprobs align with every sampled action token. No sealed data or credentials enter this process. |
| 4 · Provider qualification | Operator-approved metadata check, bounded sample, one SFT update, sampler, resume and private export tests | Record exact model ID and feature flags, storage headroom, receipts and every unsupported step. Qualification only covers operations actually tested. |
| 5 · SFT and RL pilot | Same base and renderer, budgeted SFT sweep, SFT-only baseline, bounded RL run, dev dashboard | Eligibility proposal: ≥99% valid dev episodes on the frozen panel. Among eligible SFT checkpoints select highest dev mean reward, then lower mean token count, then earlier step. If none qualifies, fix protocol on dev before RL. |
| 6 · Frozen evaluation | Freeze weights, cost coefficients, primary contrast, seed counts, sample sizes, evaluation settings and manifest digest; score sealed IID and OOD once | Paired estimates, family slices, intervals, resource use, calibration curves and stopping analysis. Preserve denominator and explain any aborted runs. |
| 7 · Research archive | Completed cards, private checksummed artifacts, reproducibility instructions and report | Independent replay of a public-style fixture and private holdout aggregate from pinned artifacts. User decides any release, license or Genesis work. |

## Phase 1 reproduction

The local implementation is based on revision `b881202ac49788cb729720b33f66cb2ef1b72b4e`. From the repository root, the following command passed all 50 tests on macOS with CPython 3.13, pytest 9.2.0 and network access disabled. It uses the local uv cache.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' \
  uv run --offline --no-project --python 3.13 --with pytest==9.2.0 \
  python -m pytest -q tests/test_golden_episode.py
```

At zero token penalty the expected returns over the exact joint law are −0.250 for stopping at reset, −0.180 for buying one reading and −0.200 for buying both. The test runs each scripted strategy through terminal scoring on every possible realization.

The [public transcript](../examples/public.json) and [private ledger](../examples/scoring.json) record one deliberately buy-both episode. The fake renderer uses one ID per UTF-8 byte. When deliberation is present, its bytes and the channel separator count toward generation. Each input is a fresh JSON observation containing the purchase history. The fixture allows 4 evidence credits, 512 generated tokens, 128 tokens per turn and 8 purchases. Replay uses the same seed and host receipts. A step ID is local to one episode.

```sh
PYTHONPATH=src python3 -m laplace_oracle.example public | diff -u examples/public.json -
PYTHONPATH=src python3 -m laplace_oracle.example scoring | diff -u examples/scoring.json -
shasum -a 256 examples/public.json examples/scoring.json src/laplace_oracle/world.py
```

| Verified bytes | SHA-256 |
| --- | --- |
| Public transcript | `9cd57574eccc105c8839c91805edfe45a1efde5d36e8f428235c2a2188ed5efb` |
| Private scoring record | `9bbf0b80bf624715d28f2db1956bb029959948967e3b2a1331491a44f505b7d3` |
| Two-sensor generator with the shared public-law interface | `18c801d6877b4a005648ea56420b5bb8d655e6f2be5d714d031f8bfbf8bc77db` |

The original Phase 1 generator file had SHA-256 `379d31ac14e9e7c5cd243cef9ae34de02fe6cf3912b744ae1f34917f31059e0a`. The shared interface added public menu and prior accessors to support the structural benchmark. Both golden JSON digests still match.

The original Phase 1 acceptance check used only the fake sampler. Subsequent provider checks and their limits are recorded below.

## Private experiment progress

- The versioned manifest covers 2,000 SFT, 512 RL, 256 development, 384 sealed IID and 512 sealed structural OOD instances. The auditor canonicalizes graph roles and parent order and checks topology and parameter overlap. Independent exhaustive policy-tree enumeration agrees with the dynamic program on the small fixtures. The two-input XOR fixture has positive joint value and zero single-input value.
- Exact reference demonstrations produced 3,315 assistant turns. Replay reconstructed all 3,315 public observations, target strings and delimiters. The pinned Inkling tokenizer reproduces the public chat template at effort zero on the copy fixture. Training and sampling prefill the same final-channel header.
- The free-tier provider accepted an optimizer update, returned sampled IDs and log probabilities, persisted a sampler and restored an optimizer-bearing state in a fresh client. The private qualification export contained a 52,175,549-byte adapter and a 934-byte PEFT config. The organization rejects private external-weight uploads. The training and sampling endpoints also rejected an external checkpoint as a direct reload source. Hosted sampler and optimizer-bearing state paths are the verified inference and resume routes.
- The primary study design and limits are recorded privately under `artifacts/experiment-v1/design.json`. Selection uses only development worlds. The registered confirmatory comparison uses three training seeds and a paired family-balanced test. A measured result requires the frozen scorecard and checkpoint inventory.

## Trained family and evaluation

Oracle Lyra, Aquila, and Cygnus are the selected supervised adapters for seeds 173, 271, and 389. Their respective 32-update RL descendants are Oracle Vega, Altair, and Deneb. The [model directory](model-directory.md) maps the public-facing names to the privately retained weights and training states.

The frozen design allocated all 128 available worlds per IID family and 226 worlds per OOD family. All four budgets and seven model arms yielded 10,752 IID and 12,656 OOD model episodes. Independently recomputing the exact reward terms gave the registered three-seed OOD difference of +0.01325. The world-and-seed bootstrap interval extends from −0.00825 to +0.03314. The matching IID difference was +0.00207 with interval [−0.00249, +0.00873]. See the [private research report](research-report.md) and [run instructions](experiment-run.md).

## Pause or revise on evidence

A seed collision, holdout exposure, mixed sampler revisions or a mismatch between the grader's reconstruction of the public history and the policy's actual input invalidates affected results. Preserve the affected manifests and classify the run before rerunning. If the optimal policy nearly always stops or exhausts its budget on development, revise prices or sensor regimes and version the benchmark before freezing. If throttling prevents the powered experiment, report the smaller pilot and its uncertainty. A failed export limits portability claims. None of these observations warrants moving to a paid model or publishing an artifact automatically.

For each handoff record the phase, revision, commands and outcomes, verified artifact digests, open failure modes, approved token/storage ceilings and the next smallest test. A calendar estimate depends on measured throughput, token lengths, checkpoints and rate limits. No fixed sprint duration is assumed.
