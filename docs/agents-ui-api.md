# Memoripy agent memory: local UI API

`memoripy ui` serves the built single-page app from `memoripy/agents/ui_static/`
and this JSON API on `127.0.0.1`. Every API request carries the header
`X-Memoripy-Token: <token>`. The server prints the URL with `?token=…`; the app
reads it from `location.search` once, keeps it in `sessionStorage`, and removes
it from the address bar. A request without the right token gets `401`.

All timestamps are ISO 8601 UTC strings. All ids are opaque strings.

## Shared shapes

```ts
type App = "claude-code" | "codex" | "manual";
type Kind = "constraint" | "preference" | "decision" | "fact" | "procedure"
          | "event" | "lesson" | "relationship" | "other";
type Status = "active" | "superseded" | "retracted" | "suppressed" | "pending";

interface MemoryCard {
  memory_id: string;
  kind: Kind;
  statement: string;          // the memory in plain words
  modality: string;           // "must" | "must_not" | "prefer" | "asserted" | …
  status: Status;
  confidence: number;         // 0..1
  trust: string;              // "user_stated" | "assistant_stated" | "external" | …
  source_class: string;       // "owner_message" | "assistant_message" | …
  project_ids: string[];      // [] = applies everywhere (personal)
  scope: string;              // "personal" | "project:<id>" | …
  valid_from: string | null;
  valid_to: string | null;
  revision: number;
  app: App | null;            // where the first evidence came from
  session_id: string | null;
  citations: number;          // number of evidence quotes
}

interface Evidence {
  evidence_id: string;
  excerpt: string;            // the stored text (may be shortened, max ~600 chars)
  span: [number, number] | null;  // character range inside excerpt that supports the memory
  occurred_at: string;
  source_class: string;
  speaker: string | null;
  session_id: string | null;
  app: App | null;
  project_id: string | null;
}
```

## Endpoints

### `GET /api/overview`

```ts
{
  store: { path: string; sqlite_version: string; warnings: string[] };
  counts: {
    memories: number; active: number; superseded: number;
    by_kind: Record<Kind, number>;
    evidence: number; sessions: number; projects: number; review: number;
  };
  tokens: {
    raw_session_tokens: number;   // estimated tokens in all ingested transcripts
    average_pack_tokens: number;  // average size of the context pack handed to an agent
    saved_percent: number;        // 0..100
  };
  provider: { name: "claude-code" | "codex" | "none"; model: string | null;
              signed_in: boolean; detail: string };
  integrations: { claude_code: boolean; codex: boolean };   // set up via `memoripy setup`
  recent_changes: Array<{
    at: string; change: "added" | "superseded" | "corrected" | "forgotten" | "quarantined";
    memory_id: string | null; statement: string; project_id: string | null; app: App | null;
  }>;                              // newest first, max 20
  projects: Array<{ id: string; name: string; path: string | null;
                    memories: number; sessions: number; last_seen: string | null }>;
}
```

### `GET /api/memories?project=<id>&kind=<kind>&status=<status>&q=<text>&limit=<n>`

All parameters optional. `{ items: MemoryCard[]; total: number }`, newest first.

### `GET /api/memories/<memory_id>`

```ts
{
  memory: MemoryCard;
  versions: Array<{                 // oldest first
    version_id: string; revision: number; statement: string;
    recorded_at: string; valid_from: string | null; valid_to: string | null;
    change: "asserted" | "replaced" | "corrected" | "superseded" | "retracted" | "suppressed";
    reason: string | null;
  }>;
  evidence: Evidence[];
  related: MemoryCard[];            // same subject or same slot (e.g. the memory it replaced)
}
```

### `POST /api/memories/<memory_id>/correct` body `{ "statement": string }`
### `POST /api/memories/<memory_id>/forget`
Both return `{ ok: true, memory: MemoryCard | null }` or `{ ok: false, error: string }`.

### `GET /api/graph?project=<id>`

```ts
{
  nodes: Array<{
    id: string;
    type: "project" | "memory" | "session";
    label: string;                 // short text for the node
    kind?: Kind; status?: Status;  // memory nodes
    app?: App;                     // session nodes
    project_id?: string | null;
    weight: number;                // 1..10, for node size
    at?: string | null;            // when it was recorded / started
  }>;
  edges: Array<{
    source: string; target: string;
    type: "in_project" | "from_session" | "replaced_by" | "related";
  }>;
}
```

At most ~400 memory nodes; sessions are included only when they produced memories.

### `GET /api/recall?q=<text>&project=<id>`

```ts
{
  query: string;
  timing_ms: number;
  items: Array<MemoryCard & {
    score: number;
    found_by: string[];            // retrieval lanes: "lexical" | "semantic" | "entity" | "temporal" | "predicate" | "recent"
    tier: string;                  // "applicable" | "other_project" | …
    why: string;                   // one sentence: why this was recalled
    evidence: Evidence[];
  }>;
  lanes: Array<{ lane: string; hits: number }>;
  pack: { markdown: string; tokens: number };      // exactly what an agent receives
  baseline: { tokens: number; label: string };     // e.g. raw transcripts of this project
  abstained: boolean;              // true when there is not enough evidence to answer
}
```

### `GET /api/sessions?project=<id>`

```ts
{ items: Array<{
    session_id: string; app: App; project_id: string | null; project_path: string | null;
    title: string;                 // first user message, shortened
    started_at: string | null; ended_at: string | null;
    user_turns: number; assistant_turns: number; raw_tokens: number;
    ingested_at: string | null; memories_added: number;
    provider: string | null; provider_tokens: number | null;
    status: "ingested" | "pending" | "failed" | "skipped"; error: string | null;
  }>;
  total: number; }
```

### `GET /api/review`

```ts
{ items: Array<{
    id: string;
    state: "quarantined" | "deferred" | "unresolved" | "proposed";   // proposed = an agent asked to remember it
    statement: string;              // what would have been remembered
    reason: string;                 // why it was held back, in plain words
    excerpt: string; source_class: string; occurred_at: string;
    project_id: string | null; app: App | null;
  }>; }
```

### `POST /api/review/<id>` body `{ "action": "approve" | "dismiss" }`
Returns `{ ok: boolean; error?: string }`.

### `POST /api/ingest` body `{ "source": "claude" | "codex" | "all"; "since_days": number; "use_model": boolean }`
Returns `{ job_id: string }`.

### `GET /api/ingest/<job_id>`

```ts
{ job_id: string; status: "running" | "done" | "failed";
  done: number; total: number; current: string | null;
  memories_added: number; provider_tokens: number;
  log: string[];                     // newest last, max 200 lines
  error: string | null; }
```

### `GET /api/health` → `{ ok: true, version: string }`
