# Tinker setup and later smoke checks

Public documentation and first-party source checked on **2026-11-24**. Account access, available throughput, an Oracle training run and external weight loading have not been tested. Set up the simulator offline first.

## Choose the exact model

| Purpose | Exact ID | Published context and USD per million tokens (uncached prefill / cached prefill / sampled / trained) |
| --- | --- | --- |
| Oracle hosted candidate | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | 64K training **and** sampling. 0 / 0 / 0 / 0 |
| Standard Mini, paid | `thinkingmachines/Inkling-2-Mini` | 64K training, up to 1M sampling. 0.15 / 0.015 / 0.50 / 0.75 |
| Longer training context, paid | `thinkingmachines/Inkling-2-Mini:peft:262144` | 256K training, up to 1M sampling. 0.15 / 0.015 / 0.50 / 1.50 |

The free row has rate limits and can throttle. Prepaid organizations need a positive balance. The public free-tier note gives no numeric throughput, reset window or end date. Organization eligibility, usable quota, promotion duration and actual accounting must be rechecked before each run. Reject absent or changed model IDs and keep paid fallback disabled on throttling. The experiment's token caps apply even when the token price is zero. [Provider model table](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) · [Machine-readable catalog](https://tinker-docs.thinkingmachines.ai/tinker/models.json)

Storage has a separate plan. The free organization-wide limits are 100 GB or 100 checkpoints, whichever is reached first. The provider describes a final save and session stop at the limit. Paid storage charges $0.10/GB/month for the entire stored amount. Check remaining headroom, expected checkpoint sizes and retention with the owner before saves. Never auto-upgrade or assume the account starts empty. [Storage terms](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)

The standard checkpoint runs three passes through its middle layers. The launch report distinguishes 26.4B total parameters, 3.4B active parameters and 5.4B weight activations per token including repeated passes. The separate variable-loop research checkpoint is publicly identified as `thinkingmachines/TML-d24-varloop-research`. It has no entry in the checked Tinker catalog. No hosted per-request loop control was verified. [Launch report](https://thinkingmachines.ai/news/inkling-2-mini/) · [Variable-loop model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)

The provider labels the base weights Apache-2.0 and links a model acceptable use policy. Record the base revision and preserve applicable license/notice text, modifications and policy references when preparing any derivative distribution. The repository, generated dataset, hosted service and resulting artifacts have separate provenance and terms. The source-and-report repository now selects Apache-2.0 for code and CC-BY-4.0 for documentation, figures and disclosed data; this does not license excluded adapters or raw study artifacts. See [licensing](licensing.md). [Base card at inspected revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/README.md) · [Provider model use policy](https://thinkingmachines.ai/model-acceptable-use-policy/)

## Configure privately

Use Python 3.11+ for the inspected SDK. During implementation, isolate the environment in .venv and lock `tinker`, `tinker-cookbook`, `tml-renderers`, tokenizer assets and transitive dependencies. Save package versions and commit hashes with the manifest. SDK source inspected at `3e952a8`, Cookbook at `8bf7dd6`. Resolve the renderer for the underlying Mini architecture using its base identity; always pass the **exact free ID** to provider requests. Golden-test the encoding, final-answer channel and stop markers from the pinned renderer. [SDK source](https://github.com/thinking-machines-lab/tinker/tree/3e952a8b979654cacc9dc68aadeb50bc418036a7) · [Cookbook model registry](https://github.com/thinking-machines-lab/tinker-cookbook/blob/8bf7dd6192a3f1fa64640a04ec54a7f6866bbd83/tinker_cookbook/model_info.py)

The operator owns account setup. Begin with [the offline configuration example](../.env.example). Supply a scoped TINKER_API_KEY from a private local secret store only in a later authorized session. Keep shell tracing off, avoid environment dumps, redact signed URLs and auth headers, and disable external experiment tracking by default. If using a local env file, restrict it to the owner and check it is ignored. Configure the approved organization/project explicitly in any later service client. Never put a token in a command argument, notebook, issue or Git remote.

## Smoke sequence for a future operator

1. **Offline.** Run the golden episode with a fake sampler, strict parser, reward calculator and token ledger. Verify that offline mode rejects network access and any paid ID fails allowlist validation. Once the SDK is installed, inspect package versions locally. No client is needed here.
2. **Account capability read, only after operator setup and authorization.** The following standalone check makes a metadata call without creating a training session. It emits no credential or account listing. If fields are missing, stop and compare the installed SDK to the pinned source. A pass establishes advertised capability only. [RestClient source](https://github.com/thinking-machines-lab/tinker/blob/3e952a8b979654cacc9dc68aadeb50bc418036a7/src/tinker/lib/public_interfaces/rest_client.py)

```python
import os
import tinker

expected = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
if os.environ.get("ORACLE_TINKER_MODEL") != expected:
    raise SystemExit("Set the exact approved free-tier ID before checking.")
models = tinker.RestClient().get_server_capabilities().result().supported_models
row = next((item for item in models if item.model_name == expected), None)
if row is None or row.trainable is not True or row.sampleable is not True:
    raise SystemExit("Free-tier capability missing or unconfirmed.")
print("Exact free-tier ID advertises training and sampling.")
```

3. **Bounded sampling, only with an approved token ceiling.** Create a sampling client with `ServiceClient.create_sampling_client(base_model=expected)`. Render one synthetic reset, call `sample` with one sample and at most 128 new tokens, then inspect the returned sequence, logprobs, stop reason and parsed action. Log actual usage. Treat truncation as a recorded outcome. Do not trigger training to diagnose a sampling failure. [SDK quickstart](https://tinker-docs.thinkingmachines.ai/tinker/quickstart/)
4. **Training round trip, separately authorized.** Create a LoRA training client with the exact candidate ID and approved rank. Process one fixture batch with `forward_backward(..., "cross_entropy")` and `optim_step`; await both results and verify finite loss and a completed step. For RL the documented `importance_sampling` loss takes aligned target tokens, behavior logprobs and advantages. Before scaling, demonstrate a saved checkpoint resumes at the intended step and yields a valid action on the fixture. [SDK operations](https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/) · [Loss input layouts](https://tinker-docs.thinkingmachines.ai/tinker/losses/)

Budget the fourth step for at most one update, one sampled fixture and the specifically approved checkpoint writes. Preflight the sum of maximum prompt, sampled and training tokens times the published rates and estimate storage separately. Use bounded retries only for known safe requests, honor provider backoff and stop at the cap. Account billing and estimated resource use belong in different fields.

## Checkpoints, export and evidence to retain

| Need | Provider operation | Verification for Oracle |
| --- | --- | --- |
| Resume training | `save_state` creates a weights path; restore using `create_training_client_from_state_with_optimizer` | Check update cursor, optimizer-bearing restore and the next fixture loss |
| Sample frozen adapter | `save_weights_for_sampler` creates a sampler_weights path | Recreate a sampling client from that path and run the pinned fixture |
| Download external weights | `save_weights_external` creates an external_weights path; `RestClient.get_external_weights_urls` returns expiring per-file links or use the checkpoint download CLI | Download privately, validate safe paths, create a list of file sizes and SHA-256 digests, re-read and hash the backup |

Inspect file layout and required base revision, then attempt a compatible runtime reload and compare fixed-prompt token probabilities to the hosted checkpoint within a declared tolerance. Preserve the training state for hosted continuation and a verified private backup before any retirement. Never treat a signed URL or hosted sampler handle as a durable export. The checked Cookbook conversion matrix does not enumerate Inkling 2 Mini. Generic export APIs exist; Mini-specific adapter conversion, merged-weight fidelity, free-tier export entitlement and local runtime compatibility remain unverified until a real round trip. [Checkpoint guide](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/) · [SDK save implementation](https://github.com/thinking-machines-lab/tinker/blob/3e952a8b979654cacc9dc68aadeb50bc418036a7/src/tinker/lib/public_interfaces/training_client.py) · [Cookbook conversion matrix](https://github.com/thinking-machines-lab/tinker-cookbook/blob/8bf7dd6192a3f1fa64640a04ec54a7f6866bbd83/tinker_cookbook/weights/README.md)
