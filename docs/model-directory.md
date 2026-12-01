# Oracle models

These six rank-16 LoRA adapters use the Thinking Machines Inkling 2 Mini base model. Each Hugging Face repository holds the original adapter configuration and weights at the pinned revision below and is public under Apache-2.0, with the base model under its own terms. Each pinned revision adds the model card, logo and license and sets `base_model_name_or_path` in `adapter_config.json`, on top of the weight upload recorded in the study's migration receipts. `adapter_model.safetensors` and every other configuration field are unchanged from that upload. Standalone inference parity remains unverified. See the [model card](model-card.md) and [licensing status](licensing.md).

| Model | Training | Verified weights |
| --- | --- | --- |
| Oracle Lyra | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Lyra/tree/a790df5340b858ae0410aa84956d8bcceadb575d) |
| Oracle Vega | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Vega/tree/1926f9b9a383e2eecf8c7970793cbafc964cd447) |
| Oracle Aquila | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Aquila/tree/b587e1d51cb481aa8e9e5b8c5b39a0c62aa23bfb) |
| Oracle Altair | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Altair/tree/17d2236631e57c069d5b06ed2e14d845e6ce639d) |
| Oracle Cygnus | Supervised | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Cygnus/tree/2bb6b7d689f2d21a6779f656f00a23ef1b09ab39) |
| Oracle Deneb | Reinforcement learning after supervised training | [Hugging Face revision](https://huggingface.co/Laplace-AI-Research/Oracle-Deneb/tree/fa167f78776fac68cec6b12a26d06587ecfc1d0e) |

The worlds and teacher turns used to train and evaluate these models are in [Oracle-Dataset](https://huggingface.co/datasets/Laplace-AI-Research/Oracle-Dataset/tree/8a453469751ccbfd6c38ebd396e72349d1e2eddf), CC-BY-4.0 for Laplace's rights. See the [dataset card](dataset-card.md).

The saved tokenizer and chat template correspond to [base revision c9d0283](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195).
