# Oracle models

These six rank-16 LoRA adapters use the Thinking Machines Inkling 2 Mini base model. Each Hugging Face repository holds the original adapter configuration and weights at the pinned revision below and is public under Apache-2.0, with the base model under its own terms. Each pinned revision, from November 27, 2026, adds the model card, logo and license and sets `base_model_name_or_path` in `adapter_config.json`, on top of the weight upload recorded in the study's migration receipts. `adapter_model.safetensors` and every other configuration field are unchanged from that upload. Standalone inference parity remains unverified. See the [model card](model-card.md) and [licensing status](licensing.md).

| Model | Training | Verified weights |
| --- | --- | --- |
| Oracle Lyra | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Lyra/tree/e9f52807b503763c8857b4dd1cacff98310acecc) |
| Oracle Vega | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Vega/tree/9559d6c9417cde32acf07f9193387aa675290b01) |
| Oracle Aquila | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Aquila/tree/51b07517110cf200eda468c69e22a0b978d1bfa6) |
| Oracle Altair | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Altair/tree/e23925e7d43fe1cc5bb5fc57ada7cc691e03e67a) |
| Oracle Cygnus | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Cygnus/tree/8014c3da3e405c76223ae62ac7271020e06e2f5d) |
| Oracle Deneb | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Deneb/tree/6a3dc2d07c2ffcf10f0061b8363842f2adda8700) |

The saved tokenizer and chat template correspond to [base revision c9d0283](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195).
