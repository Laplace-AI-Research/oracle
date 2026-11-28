# Oracle models

These six rank-16 LoRA adapters use the Thinking Machines Inkling 2 Mini base model. Each Hugging Face repository holds the original adapter configuration and weights at the pinned revision below and is public under Apache-2.0, with the base model under its own terms. Each pinned revision adds the model card and license on November 27, 2026, on top of the weight upload recorded in the study's migration receipts; `adapter_config.json` and `adapter_model.safetensors` are unchanged from that upload. Standalone inference parity remains unverified. See the [model card](model-card.md) and [licensing status](licensing.md).

| Model | Training | Verified weights |
| --- | --- | --- |
| Oracle Lyra | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Lyra/tree/4f632cbb5395ab879a8bb330cc87e4255644fbb7) |
| Oracle Vega | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Vega/tree/f8385df0ec7e6d1b30d1ad833afa44a77b934d66) |
| Oracle Aquila | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Aquila/tree/b47e81b60c46088313e53ac4e18ec82f180e6d86) |
| Oracle Altair | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Altair/tree/da446b5118da8ad528c130b53459586a82d8e3a2) |
| Oracle Cygnus | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Cygnus/tree/5596f4e362cd6be2167616964eb00646d8fff2db) |
| Oracle Deneb | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Deneb/tree/d8fdba4277af81ae0459fbe92e97ce5dd6d8b045) |

The saved tokenizer and chat template correspond to [base revision c9d0283](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195).
