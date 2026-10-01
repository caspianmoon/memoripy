# Model providers and offline behaviour

The memory service uses models only for memory jobs: assisted extraction,
embeddings, and reflection. It never chats, plans, or acts. Every provider
declares an identity (`provider`, `model`, `version`, `locality`) that is
recorded with what it produced, and no provider is ever substituted for
another silently.

## Roles

| Role | Protocol | Implementations | Without it |
|---|---|---|---|
| Extraction | `extract_memories(envelope) -> JSON` | `OpenAICompatibleExtractionProvider` | deterministic parser only |
| Embedding | `embed(texts) -> vectors`, `dimensions`, `identity` | `OpenAICompatibleEmbeddingProvider`, `HashingEmbeddingProvider` (offline, lexical-hash) | no semantic lane; lexical, predicate, entity, temporal lanes still work |
| Reflection | `reflect(envelope) -> {"lessons": [...]}` | any object with that method | deterministic reflection only |

`OpenAICompatible*` adapters talk to any endpoint that implements the OpenAI
`/embeddings` and `/chat/completions` APIs (a local Ollama, llama.cpp server,
vLLM, or a hosted service). There is no default endpoint; the host or the
daemon configuration must name one. API keys come from an environment
variable.

## Assisted extraction

* The prompt is built from the validator's contract
  (`memoripy.assisted.candidate_contract`): the exact `kind`, `modality`,
  `polarity`, and `durability` values that are accepted, and the required
  fields. A test keeps the two in sync. (Before this was done, a live model
  invented its own kinds and every candidate was rejected; the live run is
  what found it.)
* `json_mode` (default on) asks for a JSON object response.
  `request_options` is merged into every request for provider-specific
  settings, for example `{"reasoning_effort": "none"}` to turn off a
  reasoning model's thinking output (on the local qwen3:8b this cut a call
  from about 52 s to about 5 s). It cannot override the model, messages, or
  temperature.
* Every candidate is validated: typed errors for malformed payloads, an
  exact quote from the evidence, rejection when the quote's meaning or
  modality differs from the claim, no authority fields, and confidence and
  size limits.
* A rule's direction is read from the words it cites; a model cannot store a
  `must` for "never …", and a rule whose direction cannot be read from its
  quote is not stored.
* When the model leaves out the subject, the memory belongs to the speaker,
  and common model keys for profile facts (`residence`, `hometown`,
  `employer`, `favorite_drink`, …) are mapped to the parser's predicates, so
  model and parser interpretations of the same fact share one slot.
* Model output is added to the deterministic parser's output, never instead
  of it, and goes through the same admission rules.
* If the provider fails, the capture is still acknowledged and its evidence
  stored; assisted extraction is marked `deferred` and retried by a job.

## Embeddings and generations

Each embedding identity (provider, model, version, dimensions, metric) is an
**embedding generation**. When the configured identity changes:

1. a new generation is created in `building` state and a re-embedding job
   walks the store once (a rowid cursor, 64 items per batch);
2. until it completes, recall reports `degraded:reembedding_in_progress` and
   does not use vectors from two different spaces together;
3. when coverage is complete the new generation is activated and the old one
   retired (A24).

Captured evidence, extracted memories, and memories written by reflection
(episode summaries, lessons) are embedded when they are written. Items written
while the provider was down are embedded by a catch-up sweep that runs once
after each start.

If the embedding provider is unavailable, recall reports
`degraded:provider_unavailable` and still answers through the other lanes;
corrections and captures keep working (A33). A query vector is never replaced
with a different model's vector.

**Relevance floor.** Cosine similarity distributions differ between models,
so the semantic floor travels with the provider configuration
(`semantic_relevance_floor`). Choose it from the model's related and
unrelated distributions; `live.py` measures both. The hashing embedder's
default (0.35) is not a semantic threshold.

## Reflection providers

A reflection provider can propose lessons from verified attempts. Proposals
must cite real attempt ids; they are stored as `hypothesis` lessons, shown in
the `uncertain` section of context, and record `evaluation.proposed_by` with
the model identity. Switching the reasoning model does not re-embed anything
and does not change existing memories (shown by the end-to-end
demonstration).

## Portability

One live provider path was run (a local Ollama). The plan requires at least
two configurable provider paths to run the same protocol suite before
claiming practical model portability; no second endpoint or credentials were
available, so **no portability claim is made**. To run another path:

```sh
python benchmarks/aiva/live.py --base-url https://… --embed-model … --chat-model … \
    --output benchmarks/aiva/results/live-<name>.json
```

## Live results (local Ollama)

`benchmarks/aiva/results/live-ollama.json`. Ollama 0.34.4 on the
development machine (Apple M3 Pro); `nomic-embed-text` (137M, F16, 768
dimensions) and `qwen3:8b` (8.2B, Q4_K_M) with
`{"reasoning_effort": "none"}`. The labeled set is the 47-sentence
multilingual set (`multilingual.py`), author-labeled and not blind-reviewed.

| Extraction | Deterministic only | Deterministic + qwen3:8b |
|---|---|---|
| admitted memories | 35 | 47 (13 from the model) |
| precision of admitted | 1.000 [0.901, 1.000] | 0.957 [0.858, 0.988] |
| recall of expected items | 0.897 [0.764, 0.959] | 0.949 [0.831, 0.986] |
| high-impact polarity inversions | 0 | 0 |
| sentences with nothing durable that produced memories | 0/8 | 0/8 |
| same fact stored more than once | 0 | 8 |
| candidates rejected by validation | | 7 unsupported interpretation, 3 invalid value |
| model call latency | | p50 3.7 s, p95 5.0 s, max 8.1 s |

The two admissions judged unsupported are a correct consideration stored
under the model's own wording ("We considered a letterpress cover.") and a
true fact the label did not list ("I work in Ganja"). The eight duplicates
are rules and preferences the model re-worded (for example a second
`must_not` memory for the same rule with a shorter target); profile facts are
merged into the parser's slots, rules are not. Against the plan's proposed
live targets: precision of admitted propositions is 0.957 (target ≥ 0.95)
but the interval's lower bound is 0.858, and there were no polarity
inversions. Retrieval recall (target ≥ 0.90 at 10) is measured separately:
10/12 paraphrases at 3 with the live embedder here, and 1.00 at 5 in the
deterministic quality benchmark. The sets are small and author-labeled; this
is not evidence about open-domain conversation.

| Embedding (nomic-embed-text) | |
|---|---|
| paraphrase questions answered within the top 3 (no shared keywords) | 10/12 [0.552, 0.953], all found by the semantic lane |
| unrelated questions answered | 0/6 |
| cosine, related pairs | min 0.531, mean 0.650, max 0.825 |
| cosine, unrelated pairs | min 0.253, mean 0.327, max 0.374 |
| relevance floor used | 0.55, chosen before the run |
| latency | cold first call 1.1 s; warm single query p50 15 ms, p95 24 ms |

The two missed paraphrases ("Which bill have we not settled yet?" for an
unpaid invoice, "Where is the workplace now?" for the office move) scored
below the 0.55 floor; a floor near 0.45 would separate this set's related
and unrelated pairs, but it was not tuned on the same data.
