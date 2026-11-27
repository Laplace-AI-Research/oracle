# Historical Oracle experiment v1

This runbook describes the original private study. Start with [reproducibility](reproducibility.md) for commands that work from this source checkout. Private archives, hosted handles and account permissions are not included. Dates, prices and quota observations below are historical.

The run starts from Git revision `b881202ac49788cb729720b33f66cb2ef1b72b4e` plus the local working tree. The study asks whether an RL update improves budgeted binary forecasts after supervised training. All policy inputs consist of a public probability law, remaining limits and the purchased history. The sealed IID and structural OOD instances have separate private seed banks. The study files live under the ignored `artifacts/experiment-v1/` directory.

## Reproduce the input pipeline

From this checkout run `scripts/prepare-study.sh` to build the pinned Python environment, obtain the public tokenizer, generate the panels, replay every teacher turn and run the tests. With the private root seed file in place, the panel builder checks existing shards byte for byte. A fresh archive receives new roots. Preserve the original archive for exact replication. The first 50 Phase 1 tests also run independently with pytest and the Python standard library.

The training registry includes independent sensors, a copy or noisy copy of a sensor, and a common latent cause. The two structural holdouts use a noisy XOR collider and a latent switch with a copied report. The law publishes binary conditional probability tables. Priors, fidelities, prices, public source labels and menu order vary across worlds. The public conditional law determines every teacher belief and decision. The realized target affects only scoring.

The exact reference uses rational arithmetic, the option to stop, stable source-ID tie breaking and credit penalties of 0.01 per unit. The independent test enumerates contingent policies directly over complete worlds. The all-evidence control receives privileged readings. Symbolic baselines have zero generated tokens.

## Model construction

The exact free Tinker model is `thinkingmachines/Inkling-2-Mini:peft:65536:free`. The tokenizer and chat template use the public base revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`. The policy receives the published effort-zero template with a prefilled assistant text channel. Each sampled final-channel token, including the returned end delimiter, counts against the budget. The three model arms share this renderer.

The design in `design.json` fixes the training panel, learning-rate sweep, selection rule, model seeds, RL budget, target interval width and stopping rules before checkpoint selection. The proposed three-seed experiment allocates at most four supervised one-epoch runs and 96 RL batches. The model has rank-16 attention and unembedding adapters. Its MLP stays frozen. The 3,315 teacher turns contain 76,476 supervised tokens and 1,098,874 context tokens. The four complete sweeps together contain at most 4,688,140 shifted training positions. Every prompt position receives zero weight.

A full RL batch has 16 independent worlds and four trajectories per world. It uses a fresh sampler snapshot and the realized terminal score. The leave-one-out advantages are divided by 64 before summing over generated tokens. Zero-signal groups remain in the accounting. The client reconstructs the provider's reported importance-sampling loss from learner and behavior log probabilities before taking an optimizer step. The primary RL allocation permits 6,144 episodes and at most 3,145,728 generated tokens across all seeds.

For evaluation, all three seeds share the same worlds, budgets and base model. At the maximum panel size there are 25,088 model episodes across all seven checkpoints including the shared base, capped at 12,845,056 generated tokens. Actual sample sizes are fixed from development variance before sealed access. The token rates for the exact SKU are zero. Storage is metered separately. The initial provider storage response reported zero bytes, zero checkpoints and a zero per-GB-month rate. Every explicit checkpoint operation checks free storage headroom. On an empty account, confirm the active Free selection on Billing / Balance before supplying `ORACLE_VERIFIED_FREE_STORAGE_PLAN=1`. A positive API rate still blocks the write.

The fixed-history diagnostics assess stopping and posterior reporting separately. Secondary analyses include a one-seed curriculum comparison with the same training-turn multiset, a label permutation within each family, and a posterior-integrated reward estimate. The latter replaces realized Brier loss with its exact expectation given the final public history while retaining actual acquisition and generation costs. The preregistered primary estimand continues to use realized outcomes.

## Private entry points

Use `PYTHONPATH=src .venv/bin/python -m laplace_oracle.<module>` from the repository root.

| Module | Operation |
| --- | --- |
| `audit` | Reconstruct public inputs and supervised targets offline |
| `qualify` | Run the one-update free-tier qualification and verify a local adapter backup |
| `experiment` | Train, select, and retain the SFT and RL adapters |
| `evaluate` | Freeze model identities and sample sizes, then score paired sealed episodes |
| `analysis` | Reconstruct the scorecard and paired intervals from recorded episodes |
| `demo --arm NAME` | Run a selected hosted checkpoint on a fresh copy-sensor episode |

Qualifying a training state requires restoring it on a fresh client. The CE update, sampled fixture, optimizer restore and local adapter checksums succeeded. The organization rejected a request to upload the downloaded adapter. Its external checkpoint also could not be used directly in place of a hosted sampler or training state. Standalone base-plus-adapter inference parity remains unverified. Keep the hosted sampler, optimizer state and local export as distinct deliverables.

## Interrupted training and development evidence

The primary seed 173 completed both learning rates. The development selection rule chose quarter three at 0.0002. Seed 389 chose quarter four at the same rate. Both selected adapters and the seed-173 full-epoch 0.0001 candidate have private local weight and configuration files. Each local adapter contains 13,034,496 trainable parameters. The base and the selected primary SFT checkpoint produced valid terminal forecasts on 167 and 256 of the same 256 development worlds, respectively.

Seed 173 returned receipts for 32 RL updates and saved its optimizer at update 24. Seed 389 returned eight update receipts before its first RL save. The checkpoint storage guard rejected the next writes. The authenticated console displayed Paid Current, 44 checkpoints, 4.4 GB and a recurring estimate of $0.44 per month at $0.10 per GB-month. It displayed a 24-hour cooldown ending November 25 at 6:48 p.m. Pacific. The earlier zero-storage snapshot and the later console estimate measure different times. Neither is an invoice.

The two original interrupted suffixes can be checked entirely offline using the following commands from the repository root. They reconstruct 1,024 original trajectories across 16 batches and validate generated-token, active-position and zero-advantage accounting against the recorded updates.

```sh
PYTHONPATH=src .venv/bin/python -m laplace_oracle.recover 173 f40e587a72f3 --begin 24
PYTHONPATH=src .venv/bin/python -m laplace_oracle.recover 389 0b46611da1e3 --begin 0
```

After storage authorization, the recovery code used the saved behavior token IDs and log probabilities, restored the parent optimizer where applicable, and checked the loss and importance-ratio extrema before each optimizer step. Both replays diverged on the second gradient. Freshly sampled updates completed the two interrupted runs. The final model card (private archive file `experiment-v1/report/model-card.md`) records the extra work, and the [final comparison](research-report.md) includes all three seed pairs.

On the rotating-budget development panel, the seed-173 update-24 checkpoint scored −0.18541 compared with −0.17671 for its supervised parent. Both produced 256 valid terminal forecasts. The fixed public instructions explicitly tell every model that a copied reading adds no information. This measures whether the model applies that instruction to stopping and belief reporting.

## Resuming under the authorized storage plan

Before sealed evaluation, the operator authorized the existing Paid checkpoint storage plan under a $1.50/month total ceiling. The original scientific design and token-price restriction still apply. The private dated amendment is in `provider/storage-authorization-v2.json`. For the original checkout, run:

```sh
PYTHONPATH=src ORACLE_STORAGE_CAP_USD_MONTH=1.50 .venv/bin/python -m laplace_oracle.experiment
scripts/finish-study.sh
```

With the cap enabled, the storage check combines current listed checkpoints with the organization meter for other owners and reserves one GB for concurrent writes. It checks the published gross rate against $0.10/GB-month. Other users' independent writes and later rate changes are outside the launcher's control.

## Offline evaluation replay from the final private archive

If authorized access to the private archive is available, restore its contents under `artifacts/experiment-v1/` in the matching source checkout. The source ZIP and file hashes are under `archive/`. Use the pinned environment in `python-lock.txt` and the saved tokenizer. From the checkout, these commands reconstruct each terminal ledger from the original public prompt and sampled IDs, then recompute the family-balanced scorecard and intervals.

```sh
export PYTHONPATH=src
.venv/bin/python -m laplace_oracle.replay iid
.venv/bin/python -m laplace_oracle.replay ood
.venv/bin/python -m laplace_oracle.analysis
.venv/bin/python -m laplace_oracle.weight_audit
```

An identical replay checks the existing immutable receipts byte for byte. To reproduce a learned copy-sensor example from recorded output, inspect the public episode and separate scoring JSON under `diagnostics/examples/<checkpoint>/`. Running `demo` instead starts a new hosted sampling request.


## Oracle model family

| Supervised model | RL descendant | Training seed |
| --- | --- | ---: |
| Oracle Lyra | Oracle Vega | 173 |
| Oracle Aquila | Oracle Altair | 271 |
| Oracle Cygnus | Oracle Deneb | 389 |

Run a hosted example by name with `PYTHONPATH=src .venv/bin/python -m laplace_oracle.demo --arm "Oracle Aquila"`. The private model directory maps each name to its frozen sampler and local weight checksum.
