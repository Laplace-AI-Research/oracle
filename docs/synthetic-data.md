# Synthetic worlds and splits

## Generator

Use finite binary Bayesian networks. In topological order sample hidden nodes from Bernoulli CPT entries, sample the target from its parents, and generate all potential readings conditionally on their sensor parents. The study predicts a realized target. Keep outcome sampling noise distinct from uncertainty about the world. Start with exact enumeration (a suggested ceiling is 12 binary nodes) to compute posterior probabilities, predictive observation distributions and teacher labels on small worlds. Cross-check enumeration against analytical fixtures and simulated frequencies with binomial tolerances.

| Family | Example public law | Scientific use |
| --- | --- | --- |
| Independent sensors | Multiple conditionally independent noisy views of Y with distinct accuracies and prices | Bayes update, useful versus overpriced evidence |
| Shared source | Two views descend from the same noisy latent instrument; include exact copies and near-copies | Double counting and contradiction |
| Common cause | A latent regime drives Y and several sensors, with published regime prior | Marginalization and correlated signals |
| Held-out topology | Two independent bits meet at a collider, e.g. Y is their noisy XOR; each bit has a purchasable view | Synergistic evidence, greedy failure |
| Held-out composition | A regime switches which sensor is informative and one of its reports is duplicated | Transfer to a new dependency pattern |

Specify all tables explicitly in the family registry; validate DAG acyclicity, normalized rows, names, price ranges and reachability. Draw bounded noise and priors on a declared grid (starter examples: fidelities 0.55, 0.70, 0.80, 0.95; priors 0.2, 0.5, 0.8). Include independent distractors, informative negative evidence and overlapping price/reliability distributions. Sample conflicting reports via the joint law. Avoid filtering realized episodes for contradictions in the primary study; mark them for diagnostic slices, or disclose selection and altered priors.

## Split before simulation

1. Assign each mechanism and graph template to a versioned registry. Compute a canonical signature invariant to node names and ordering, retaining target/observable roles, directed edges, deterministic relations and mechanism class. Store an additional topology-only signature; reserve entire topology classes for the structural OOD test. Check graph isomorphism on candidate hash collisions and across the structural boundary.
2. Use disjoint root seed banks for train, development, IID test and structural OOD test. Train and IID may share template definitions by design. Each named OOD family is excluded, including isomorphic forms, from training, SFT teachers, curriculum and tuning. Reserve separate development-only shifts. Freeze the mapping before generating trajectories.
3. Derive separate deterministic random streams for topology, parameters, latent state, each independent noise source, rendering and policy sampling using a stable hash of namespace/version and seed. A duplicated instrument reuses its parent's draw. Cache potential readings to pair arms on exactly the same world. Vary public source IDs, order and wording independently of the label.
4. Maintain a sealed private ledger of instance IDs and roots. Training jobs receive only train and allowed dev paths. Audit disjoint instance hashes and same-world renderings across partitions, shared structural signatures where forbidden, and membership of every teacher trajectory. Report achieved class, graph and budget counts and prevalence by split.

## Dataset records and provenance

| Record | Required fields | Reader |
| --- | --- | --- |
| World manifest | schema/generator revision, seed namespace, template and graph hashes, CPT values, role mapping, split, potential outcomes, label | Simulator and private evaluator |
| Public episode | schema, question, generative description, menu, budgets, history of acquired evidence | Policy, including all baseline policies |
| Demonstration | replay key, pre-action public view, teacher action, rounded p, teacher type and version | SFT builder; render only the view and action |
| Rollout ledger | attempt/step IDs, policy/sampler revision, exact output IDs and sampled logprobs, action, observations, counters, terminal reason, reward components | Trainer and auditor; joins to private labels outside the prompt |
| Split manifest | family allowlists, salted instance digests, counts, generator config hash, content SHA-256, creation revision | Private research archive; publish only appropriate summaries |

Write immutable versioned shards and a manifest sorted by stable keys. Record encoding, deterministic serialization, dependency lock and RNG algorithm. Verify checksums on read; a resumed job must consume the same next batch and checkpoint. Report true independence at the world/template level. Multiple phrasings, budgets or rollouts of one world do not multiply the effective test sample. Reserve toy fixtures distinct from any sealed world for shareable replay examples.
