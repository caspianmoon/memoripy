# AEO campaigns: Memoripy's screens inside a host app (embed)

An AEO platform (the host app) can show Memoripy's screens for a brand. The same Memoripy UI is built a
second way: an **embed bundle** the host mounts inside its own page. The host collects the answers, checks
access, and talks to the brand's memory (`memoripy.aeo.service`).

## The idea, mapped from agent memory

| Agent memory (local app) | AEO (inside the host) |
|---|---|
| project (hub on the map) | **campaign** (a set of facts the brand wants AI engines to state) |
| session (a Claude Code / Codex chat) | **answer** (one AI engine's answer to one tracked prompt, collected by the host) |
| app (`claude-code`, `codex`) | **engine** (`chatgpt`, `gemini`, `perplexity`, `claude`, `copilot`, `overview`, … ; label from `engine_label`) |
| memory from your own words | two kinds: **truth** (the brand's own facts, `source_class: "owner_configuration"`) and **engine claims** (what an engine said about the brand, `source_class: "external_content"`, `speaker` = engine label) |
| "Read new sessions" | **"Read new answers"** |

Every memory card in AEO mode also carries:
- `verdict`: `"current" | "outdated" | "wrong" | null` — for engine claims, compared with the campaign's truth (null for truth memories or claims about something no message covers)
- `speaker`: engine label for engine claims ("ChatGPT"), `null` for truth
- `message_id`: the campaign message the memory is about, when known

Overview in AEO mode adds `mode: "aeo"`, `brand: { name, domain }`, and `projects` holds the campaigns
(`id`, `name`, `memories`, `sessions` = answers read, `last_seen`). `integrations` and `provider` are
omitted (the host runs the model).

## Mounting

`npm run build:embed` writes `dist-embed/memoripy-aeo.js` (one ES module, React bundled in, CSS injected
by the module and scoped under `.mp-embed`; no global selectors such as `body`, `html`, `:root`, `*`).

```js
const { mount } = await import('/aeo-memory/memoripy-aeo.js')
const unmount = mount(element, {
  mode: 'aeo',
  theme: 'dark' | 'light',        // the embed has its own switch too; this is the start value
  brand: { name: 'Acme', domain: 'acme.example' },
  canEdit: true,                   // false for viewers: no create/edit/delete/correct/forget/review/ingest
  isOwner: true,                   // only owners may start "Read new answers" (it spends model requests)
  request: (path, { method, body }) => Promise<json>,  // the host's own fetch: adds cookies/CSRF, throws Error(message) on 4xx/5xx
})
```

`path` is relative: the embed calls `request('overview')`, `request('graph?campaign=…')` etc. The host maps it
to its own API for the brand. No token handling, no `?token=`, no `?mock=` in embed mode
(keep mock support for development only). Routing is in-memory (no `location.hash` writes: the host owns the
address bar). Escape and focus must stay inside the embed's dialogs.

## Endpoints (all relative to the base above)

Same shapes as `docs/agents-ui-api.md`, with the AEO additions above:
`GET overview`, `GET memories?campaign=&kind=&status=&q=&limit=`, `GET memories/<id>`,
`POST memories/<id>/correct {statement}`, `POST memories/<id>/forget`, `GET graph?campaign=`,
`GET recall?q=&campaign=`, `GET sessions?campaign=` (answers: `title` = prompt text, `app` = engine id,
`engine_label`), `GET review`, `POST review/<id> {action}`, `POST ingest {since_days}` → `{job_id}`,
`GET ingest/<job_id>`.

Campaign management (new screen **Campaigns**, AEO mode only):
- `GET campaigns` → `{ campaigns: [{ id, name, goal, status, launchedOn, messages: [{ id, subject, statement, url, validFrom, history: [{statement, validFrom, validTo, url}], phrasings, wrong }], promptIds, revision, updatedAt }], prompts: [{ id, text, purpose, active }] }`
- `POST campaigns {name, goal, status, launchedOn, promptIds, messages:[{id?, subject, statement, url, validFrom, phrasings, wrong}]}` → `{ campaign }`
- `PATCH campaigns/<id> {…same…, revision}` → `{ campaign }` (409 when `revision` is stale: tell the user to reload)
- `DELETE campaigns/<id>` → `{ removed }`
Changing a message's statement creates a new version; the old one moves into `history` with its dates.
Limits: 12 messages per campaign, 50 prompts, statement ≤ 600 chars, subject ≤ 120.

## Copy in AEO mode

Use the brand's words: "campaigns", "answers", "engines", "what ChatGPT says about {brand}". Verdicts:
Current (green), Outdated (amber), Wrong (red). Recall placeholder: "What does ChatGPT say about {brand}'s
pricing?". The token comparison on Recall stays (pack vs the raw answers). Empty states should point to
Campaigns ("Create a campaign with the facts you want engines to state") and Answers ("Read new answers").

## Addendum: the AEO console (actions, impact, value)

The console covers everything a brand does in the host app: an opportunity the host suggested → the action they took (status history, the day it went
live, the URL) → what changed per engine (against control prompts, after that engine's lag window) →
AI visits, conversions and revenue that followed. Value is shown in three columns that are NEVER summed:
**Observed** (tracked AI visits → conversions → revenue, a floor), **Self-reported** (later), **Modelled**
(later). Use the IAB words: observed values are "AI-Recommended (tracked)"; anything modelled is labelled.

New screens (AEO mode): **Actions** (the ledger) and **Value**. The map gains action nodes (between a
campaign/topic hub and the engine claims they target) and outcome badges on them.

### `GET actions?campaign=&status=`
```ts
{ items: Array<{
    id: string;                       // stable action id
    title: string;                    // e.g. "Update /pricing for 'best AI visibility tool'"
    kind: "content" | "source" | "fact" | "task" | "publish";
    origin: "opportunity" | "task" | "campaign" | "publish";
    status: "open" | "planned" | "done" | "declined";
    history: Array<{ status: string; at: string }>;          // oldest first
    topic: string | null; campaign_id: string | null;
    target_url: string | null; live_url: string | null; live_at: string | null;   // live_at: day it went live
    prompts: number;                  // target prompts
    engines: Array<{
      engine: string; engine_label: string;
      verdict: "too_early" | "up" | "down" | "no_change" | "not_enough";
      read_after: string | null;      // first day of this engine's reading window (for too_early: "read from <date>")
      read_until: string | null; window_complete: boolean;            // false: the reading is "so far"
      delta: { value: number; low: number; high: number; method: "prompts" | "answers" } | null;   // percentage points, target minus control, 95% range
      before: number | null; after: number | null;                   // target mention rate, %
      control_before: number | null; control_after: number | null;
      answers: { target: number; control: number };
      cited_url: { before: number; after: number } | null;           // answers citing the live URL
    }>;
    value: { visits: { before: number; after: number }; conversions: { before: number; after: number };
             revenue: { before: number; after: number; currency: string | null } } | null;  // observed, on the live URL
    memory_id: string | null;
  }>;
  method: { baseline_days: number; window_days: number; lag_days: Record<string, number>; note: string };
}
```
Action ids contain `:` and other characters: the embed writes them with `encodeURIComponent(id)` inside the
path (`actions/${encodeURIComponent(id)}`, `actions/${encodeURIComponent(id)}/live`).

Actions are also memories (written by `POST refresh`): a memory card and a map node whose `action` is set
(`{ id, title, status, live_at, outcomes: [{ engine, engine_label, verdict, delta }], value }`, `speaker: "the host"`)
is an action; its hub is its campaign, else its topic (`topic-<slug>`), else `actions`. Each new outcome is a
new version of the same memory, so the memory's history is the action's progress. `overview.actions` = how
many actions the memory holds. On the map, draw action nodes with a distinct shape and colour them by their
best outcome (up = green, down = red, no_change/not_enough = grey, too_early = outlined).

### `GET actions/<id>` → `{ action: <same item>, weekly: Array<{ week, engine, target, control, n_target, n_control }>, control_prompts: Array<{ id, text }>, target_prompts: Array<{ id, text }>, evidence: Array<{ engine, captured_at, excerpt, answer_id }> }`
### `POST actions/<id>/live { url, date }` → marks the day the change went live (editors and owners).
### `POST refresh` → `{ job_id }` (same job shape as ingest): recomputes actions/impact/value and writes them into the memory.
### `GET value?campaign=`
```ts
{ currency: string | null;
  observed: { visits: number; conversions: number; revenue: number;
              by_engine: Array<{ engine, engine_label, visits, conversions, revenue }>;
              weekly: Array<{ week, visits, conversions, revenue }> };   // last 26 weeks
  pipeline: { connected: boolean; contacts: number; deals: number; open: number; won: number;
              history: Array<{ day, contacts, deals, open, won }> } ;     // HubSpot AI Referrals, when connected
  sources: { pixel: boolean; ga4: boolean; shopify: boolean; hubspot: boolean };
  breakage: { status: "ok" | "drop" | "no_data"; message: string | null };   // tagged AI sessions fell sharply
  notes: string[];          // e.g. "Tracked AI visits are a floor: apps and copied links arrive without a referrer."
}
```
Empty states: no pixel/GA4 → explain how to connect (the host app’s website settings), with the floor caveat.
