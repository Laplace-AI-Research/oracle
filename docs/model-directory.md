# Oracle models

These six rank-16 LoRA adapters use the Thinking Machines Inkling 2 Mini base model. Each Hugging Face repository holds the original adapter configuration and weights at the pinned revision below and is public under Apache-2.0, with the base model under its own terms. Each pinned revision adds the model card, logo and license and sets `base_model_name_or_path` in `adapter_config.json`, on top of the weight upload recorded in the study's migration receipts. `adapter_model.safetensors` and every other configuration field are unchanged from that upload. Standalone inference parity remains unverified. See the [model card](model-card.md) and [licensing status](licensing.md).

| Model | Training | Verified weights |
| --- | --- | --- |
| Oracle Lyra | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Lyra/tree/12a2b526a7a4cce6b7bbff91bdac372447c74a4f) |
| Oracle Vega | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Vega/tree/3605357f7b3ae71057b90c9dcb9de01f3e1dfff8) |
| Oracle Aquila | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Aquila/tree/d6fdae57d0a918daa01c74d59ea369c1a64db73c) |
| Oracle Altair | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Altair/tree/e20a082e3ae1fbdf79fb87a4ebb28e9326b0102a) |
| Oracle Cygnus | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Cygnus/tree/f6d26790a0b057566a8d4fc31198018ecc3160b8) |
| Oracle Deneb | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Deneb/tree/80c1363cb5d517dce19f3d277e988bafb22f2920) |

The saved tokenizer and chat template correspond to [base revision c9d0283](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195).
