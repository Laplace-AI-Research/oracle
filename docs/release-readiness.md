# Release readiness

The owner authorized pushing the prepared work to main and finalizing release choices on November 27, 2026. **Keep this repository and all model repositories private.** This is a source-and-report candidate, not a public release or a model distribution. The audit baseline is `849b0165111d542ec60bd2f9efc9064e043b6083`.

## Locked decisions

- Code: Apache-2.0. Documentation, figures, disclosed fixture and aggregate data: CC-BY-4.0. [Licensing](licensing.md), [NOTICE](../NOTICE) and the [machine-readable policy](release-policy.json) define the exact scope. Third-party rights are not granted by assertion.
- Included evidence: the scripted toy fixture, report, figures and aggregate scorecard. Private roots, sealed episodes/manifests, raw token traces, weights, account records and hosted handles stay excluded. The public candidate does not independently reproduce learned results; its scope is explicitly fixture and aggregate inspection.
- Models: retain private adapters separately. Any public model distribution requires a separate agreement/notice/terms review and owner authorization. Standalone adapter inference parity is unverified and is not a source-release requirement or claim.
- Metadata: project version 0.1.0 remains the existing software version; citation names Laplace AI Research. No release tag, DOI or public publication date is created. Draft notes describe this exact scope. Keep existing author-history metadata; do not rewrite history for polish.
- Playground: Devin owns the separate website implementation. This task changes neither the website nor its visibility or deployment. Recorded demonstrations must remain identified as recorded model behavior and exact calculations.
- Publication: a later explicit owner action. A private main push and selected licenses do not authorize publication.

## Checks and repository controls

Local validation passed 77 tests with the pinned tokenizer and all historical dependencies in a fresh Python 3.13 environment; Python 3.11 passed 50 golden-episode cases. Private-artifact replay verified all 23,408 episodes and analysis reproduced the original immutable scorecard and intervals. The raw inputs stay private. Hosted sampling/training and fresh private HF downloads were not performed. A fresh metadata read confirmed that all six HF repositories remain private at the pinned revisions in the model directory.

The release checker validates local documentation links, fixture records, scorecard digest, license/policy presence and candidate boundaries. Gitleaks retains default detection rules and only exact exceptions for public tokenizer asset digests verified by fresh pinned-revision downloads. Shell syntax, Python compilation, workflow lint and whitespace checks pass locally. Hosted Linux results and any repository-control limitations must be reported from the actual pushed revision; local results do not substitute for them.

GitHub-native secret scanning was disabled in the initial audit. Do not purchase or enable paid security services without owner authorization. The committed Gitleaks job is the repository's credential-scanning control, and it runs on every push and pull request. GitHub returned HTTP 403 (upgrade required) for private branch protection and rulesets on this account, so required checks cannot currently be enforced on main without an upgrade. No upgrade was made. GitHub Actions are restricted to the two exact pinned checkout/setup-python revisions used by this workflow, and full action SHA pinning is required by repository settings. Main pushes remain an owner-controlled operation; verify CI before treating a revision as ready. The private vulnerability-reporting API returned HTTP 404 for this private repository. Use the existing private owner channel described in SECURITY.md.

## Remaining limits

The 95% world-and-seed RL interval includes zero; the prior-only baseline beats every trained adapter on OOD net reward. The copy diagnostic is a fixed history. The all-evidence row has privileged free observations. Three seeds, two structural holdouts, short binary tasks and unknown pretraining overlap constrain generalization. No real-world forecasting, across-seed RL improvement, new inference run or standalone model compatibility is claimed.

These are documented scientific and distribution limits, not unfinished promises. Re-run offline checks and Gitleaks after changes. A clean scan only covers accessible scanned content, not inaccessible/deleted remote objects or all possible secret formats.
