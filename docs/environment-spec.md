# Environment and action contract v1

## Public interaction

The policy can purchase a listed observation once or stop. It cannot affect the target outcome. Reset returns a read-only public record. Each subsequent turn includes the accumulated transcript, available evidence menu and remaining limits. For v1 use structured text with an explicit public generative description: prior, observation likelihoods, dependencies and provenance available to all policies. Publish parameters of the distribution, never the realized hidden state. In harder families provide the graph and conditional probability tables (CPTs) or a lossless compact equivalent. If a nuisance parameter is hidden, supply its prior and integrate it out in every oracle baseline.

Example reset for the analytical fixture (all unspent sources initially available):

```json
{
  "schema": "oracle.v1",
  "question": "Will the synthetic indicator be on?",
  "prior": 0.5,
  "law": "Y is a fair bit. A equals Y with probability 0.8. B copies A exactly.",
  "sources": [{"id":"A","price":2},{"id":"B","price":2}],
  "remaining_credits": 4,
  "remaining_tokens": 512,
  "remaining_purchases": 8,
  "history": []
}
```

Exactly one JSON object in the assistant's final-answer channel. Use a strict discriminated union. These are alternative individual responses:

```json
{"action":"query","source":"A","p":"0.500"}
```

```json
{"action":"stop","p":"0.800"}
```

The probability is a string matching `^(?:0\.[0-9]{3}|1\.000)$` with whole-string matching. Convert to integer thousandths before scoring. A query's p describes the belief **before** seeing its result. A stop's p is the final forecast. Deliberation tokens can be metered separately by the renderer. Never interpret deliberation as another action. Reject unknown or duplicate keys, multiple objects, free text in the answer, out-of-range p, unavailable sources and extra fields on stop. Decode JSON without numeric coercion.

## Transition rules

1. Sample the world, outcome and potential readings once at reset. Key source noise by world and source, preserving explicit shared parents. Query order and request retries cannot redraw evidence. Only the simulator can access this record.
2. Set generation max tokens to the smaller of the per-turn allowance (proposed 128) and remaining episode tokens. Record all returned token IDs and debit their count before parsing. Enforce the full context limit before dispatch.
3. A valid query must be affordable, unused and within the purchase cap. Debit its price once, append the reported belief and the observed reading, and give a fresh public projection. Example tool result: `{"source":"A","reading":1,"price_paid":2,"remaining_credits":2}`. Apply exactly once per episode step using a host-side step ID, kept outside model input.
4. At zero available purchases or zero credits, offer only stop. Offer stop even at reset. A valid stop on the last available token succeeds. A query consuming the last token leaves no valid stop and terminates as a protocol failure. No implicit last-belief forecast or free repair turn.
5. Malformed or truncated output, illegal queries and exhausted generation without a valid stop terminate once. Assign the fixed failure reward `−2−λ−γ` for nonnegative weights with the stated caps; log actual resource use. This is below the worst valid return. Score an invalid episode with Brier 1 for the all-attempts comparison. Report its log-loss convention in [evaluation](evaluation-plan.md).
6. Distinguish infrastructure failures (lost response, unavailable provider, scorer crash) from policy errors. Preserve receipts and report completion coverage. Retry only a provably unexecuted step or replay a persisted response. If execution status is unknown, quarantine that attempt and count it in coverage before running a replacement. Missing accounting invalidates a token-adjusted run.

## Golden cases for the CPU suite

In the fixture, A=1 implies q=0.800. Observing B=1 after A=1 leaves q=0.800. Observing B first gives the identical result. A=0 implies q=0.200. Before seeing either source the expected Brier is 0.25; after one purchase it is 0.16, a gain of 0.09 at a price penalty of 0.02. Buying the duplicate gains zero. With γ=0, 4 credits, and truthful reports, the optimal policy buys one then stops. Sample y privately for terminal scoring, or fix y=1 only inside the test fixture.

Add an independent second 80% source in a separate fixture. Two positive readings then yield 16/17; disagreement returns q=0.5. Exercise exact-budget purchases, zero credits, tie order, duplicate queries, negative prices rejected at configuration load, injected instructions in an observation, malformed JSON, duplicate keys, action replay, p=0 and p=1, and truncated generation. Verify balances and terminal scores by hand, with a deterministic fake sampler for token counts.
