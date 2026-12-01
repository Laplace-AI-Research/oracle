# Release notes

Oracle studies evidence acquisition and stopping in synthetic binary worlds. This release includes the six adapters, the simulator, exact reference policy, training/replay source, offline tests, scripted fixture, research report, aggregate results and artifact cards.

Across three paired training seeds, the OOD RL reward change is +0.01325 with a 95% world-and-seed interval of [-0.00825, +0.03314]. The interval includes zero, and the prior-only baseline beats all six trained adapters on OOD net reward. The copy-sensor fixture shows that stopping correctly need not imply reporting the correct posterior.

No real-world forecasting claim is made. Original episode replay requires private artifacts. The code uses Apache-2.0; documentation, figures and included data use CC-BY-4.0. The six adapters are Apache-2.0 for Laplace's rights and are distributed from the Hugging Face repositories in the [model directory](model-directory.md); the base model stays under its own terms, and standalone inference parity is unverified. The worlds and teacher turns are in [Oracle-Dataset](https://huggingface.co/datasets/Laplace-AI-Research/Oracle-Dataset), CC-BY-4.0. The [System Card](https://laplaceresearch.org/oracle/system-card/) documents the release. See [release readiness](release-readiness.md) for the launch steps.
