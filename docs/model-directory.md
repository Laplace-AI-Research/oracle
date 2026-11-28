# Oracle models

These six rank-16 LoRA adapters use the Thinking Machines Inkling 2 Mini base model. Each Hugging Face repository holds the original adapter configuration and weights at the pinned revision below and is public under Apache-2.0, with the base model under its own terms. Each pinned revision, from November 27, 2026, adds the model card, logo and license and sets `base_model_name_or_path` in `adapter_config.json`, on top of the weight upload recorded in the study's migration receipts. `adapter_model.safetensors` and every other configuration field are unchanged from that upload. Standalone inference parity remains unverified. See the [model card](model-card.md) and [licensing status](licensing.md).

| Model | Training | Verified weights |
| --- | --- | --- |
| Oracle Lyra | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Lyra/tree/d1224c9db48d5b37f54731c527f257f070dd22e8) |
| Oracle Vega | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Vega/tree/49485bf3166eb552ecb7cf678bb4957aa217c509) |
| Oracle Aquila | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Aquila/tree/419882540d0a0fdc8a18e1c692d5f6e0adce5481) |
| Oracle Altair | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Altair/tree/23455907dd688b48c68a8ee5c34518e97277bea3) |
| Oracle Cygnus | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Cygnus/tree/89df2be3ce0d6fd89e58260cf2c374c4fc2d5355) |
| Oracle Deneb | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Deneb/tree/9e5931f85debc126f89189678252b208b8bceb04) |

The saved tokenizer and chat template correspond to [base revision c9d0283](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195).
