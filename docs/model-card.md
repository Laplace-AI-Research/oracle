# Laplace Oracle model card

## Identity and access

Six internal rank-16 LoRA adapters were trained through `thinkingmachines/Inkling-2-Mini:peft:65536:free`. The provider did not expose an immutable serving-weight revision. The public tokenizer/chat template revision is `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`; this does not attest serving-weight identity. Names and pinned private weight revisions are in the [model directory](model-directory.md). No weights are included in this code repository.

| Supervised model | RL descendant | Seed | Selected SFT quarter |
| --- | --- | ---: | ---: |
| Oracle Lyra | Oracle Vega | 173 | 3 |
| Oracle Aquila | Oracle Altair | 271 | 3 |
| Oracle Cygnus | Oracle Deneb | 389 | 4 |

## Training and selection

Attention and unembedding adapters are trainable; the MLP is frozen. SFT uses cross-entropy on assistant output and the end delimiter, with prompt positions masked. The 3,315 exact teacher turns have 76,476 supervised tokens. The first seed compares learning rates 0.0001 and 0.0002; the selected rate is 0.0002. Quarter selection uses validity >=99% on 256 development worlds, then highest mean net reward, fewer output tokens, earlier quarter and lower learning rate.

Each delivered RL lineage has 32 scheduled batches of 16 worlds and four trajectories per world, learning rate 0.00003, leave-one-out advantages and an importance-sampled token-sum objective. RL temperature is 1; evaluation temperature is 0. All arms use effort zero, the same final-channel renderer, at most 128 generated tokens per turn and 512 per episode. The full [runbook](experiment-run.md) preserves interruption and recovery details. Historical gradient replay diverged; fresh trajectories completed the runs. Superseded work is not additional independent replication.

## Evaluation and intended use

The [report](research-report.md) and [aggregate scorecard](results/scorecard.json) cover seven arms and 23,408 held-out model episodes. OOD RL minus SFT mean reward is +0.01325; its 95% world-and-seed interval [-0.00825, +0.03314] includes zero. The prior-only baseline beats every trained adapter on OOD net reward. All six adapters produced valid terminal forecasts on these panels; base validity was 52.5% on OOD. A fixed copy-sensor diagnostic reveals probability over-updating despite stopping correctly.

Intended use is controlled synthetic evidence-acquisition research. Three seeds, two held-out mechanisms, fixed templates and short horizons limit inference. This is not evidence of real-world forecasting accuracy or suitability for financial, medical or other consequential decisions.

## Portability and terms

Local export checksums and hosted optimizer restore were verified in the original study. This staging audit replays recorded outputs; it does not rerun hosted inference or training. Downloaded base-plus-adapter numerical parity remains unverified. No tested standalone inference recipe is available, and the provider rejected external adapter reimport for the experiment account.

The release decision is to retain adapters privately and exclude them from this source-and-report release. Public adapter distribution is a separate, unapproved operation requiring its applicable agreement, notices and adapter terms. The base card identifies Apache-2.0 and a model use policy; see [licensing and provenance](licensing.md). Private Hugging Face links do not imply public access or approved redistribution.
