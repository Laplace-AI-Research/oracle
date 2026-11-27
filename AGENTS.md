# Working on Laplace Oracle

Read README.md, docs/milestones.md and the specification for the phase you are implementing. This repository contains the implemented simulator and a completed private study. See docs/release-readiness.md for the current release boundary. Treat status and artifact claims as evidence requirements. Update the relevant milestone only after the expected files and checks exist.

## First implementation session

1. Inspect repository status and applicable local instructions. Preserve existing work. Create a small typed Python package and CPU-only tests using the existing tooling, or a pyproject and pytest if starting from this revision.
2. Build deterministic reset, strict action parsing, one sensor purchase, stop and scoring. Use the golden episode and its boundary cases in [the environment contract](docs/environment-spec.md). Keep transport, RNG, scoring and model formatting separate.
3. Demonstrate that the fixed seed replays and the duplicate observation cannot change the exact posterior. Report the test command, result and one transcript with its private scoring data in a separate record.
4. Finish the offline baselines and split audit before introducing a model client. Use [the milestones](docs/milestones.md) to find the next verified deliverable.

## Research constraints

- The policy receives only the public observation and its history. Use a narrow typed adapter. Reward, hidden values, posterior labels, RNG seeds and evaluator metadata stay in the simulator or scorer. Treat policy output as untrusted data.
- Freeze schema, scorer, cost units, structural split manifest and model selection rule before sealed evaluation. Version changes and preserve earlier evidence. Any use of test feedback for development consumes that test set.
- Record the repository revision, generator and dataset digests, exact model ID, tokenizer/renderer revisions, model sampling settings, budgets and failures. Keep these distinct from a narrative summary.
- No secrets, raw account logs, signed links, large generated data, weights or sealed test manifests in Git. Read credentials only from the operator's environment. Network calls, training, paid fallback, changes to billing, destructive cleanup and public release need the user's explicit authorization for that operation. Keep operation authorization scoped to the current user request; release staging does not authorize publication, hosted training or billing changes.
- Preserve Claude compatibility files if introduced. Use small changes and run the narrowest meaningful offline checks after each phase. Report all exclusions, failed runs and unverified provider behavior alongside results.
