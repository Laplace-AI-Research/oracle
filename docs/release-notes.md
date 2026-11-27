# Draft release notes

Oracle studies evidence acquisition and stopping in synthetic binary worlds. This candidate includes the simulator, exact reference policy, training/replay source, offline tests, scripted fixture, research report, aggregate results and artifact cards.

Across three paired training seeds, the OOD RL reward change is +0.01325 with a 95% world-and-seed interval of [-0.00825, +0.03314]. The interval includes zero, and the prior-only baseline beats all six trained adapters on OOD net reward. The copy-sensor fixture shows that stopping correctly need not imply reporting the correct posterior.

No real-world forecasting claim is made. Original episode replay requires private artifacts. The code uses Apache-2.0; documentation, figures and included data use CC-BY-4.0. Adapters remain private and outside the source-and-report release; standalone inference parity is unverified. See [release readiness](release-readiness.md) before assigning a tag or publishing these notes.
