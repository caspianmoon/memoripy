// Shapes from docs/agents-ui-api.md. Keep in step with the backend.

/** Agent memory: "claude-code" | "codex" | "manual". AEO: the engine id ("chatgpt", "gemini", "perplexity", "claude", "overview", …). */
export type App = "claude-code" | "codex" | "manual" | (string & {});
export type Verdict = "current" | "outdated" | "wrong";
export type Kind =
  | "constraint"
  | "preference"
  | "decision"
  | "fact"
  | "procedure"
  | "event"
  | "lesson"
  | "relationship"
  | "other";
export type Status = "active" | "superseded" | "retracted" | "suppressed" | "pending";

export interface MemoryCard {
  memory_id: string;
  kind: Kind;
  statement: string;
  modality: string;
  status: Status;
  confidence: number;
  trust: string;
  source_class: string;
  project_ids: string[];
  scope: string;
  valid_from: string | null;
  valid_to: string | null;
  revision: number;
  app: App | null;
  session_id: string | null;
  citations: number;
  // AEO mode only
  action?: MemoryAction | null; // set when the memory is a host action (speaker "the host")
  verdict?: Verdict | null;
  speaker?: string | null;
  message_id?: string | null;
}

export interface Evidence {
  evidence_id: string;
  excerpt: string;
  span: [number, number] | null;
  occurred_at: string;
  source_class: string;
  speaker: string | null;
  session_id: string | null;
  app: App | null;
  project_id: string | null;
}

export type ChangeType = "added" | "superseded" | "corrected" | "forgotten" | "quarantined";

export interface RecentChange {
  at: string;
  change: ChangeType;
  memory_id: string | null;
  statement: string;
  project_id: string | null;
  app: App | null;
}

export interface ProjectSummary {
  id: string;
  name: string;
  path: string | null;
  memories: number;
  sessions: number;
  last_seen: string | null;
}

export interface Overview {
  store: { path: string; sqlite_version: string; warnings: string[] };
  counts: {
    memories: number;
    active: number;
    superseded: number;
    by_kind: Record<Kind, number>;
    evidence: number;
    sessions: number;
    projects: number;
    review: number;
  };
  tokens: {
    raw_session_tokens: number;
    average_pack_tokens: number;
    saved_percent: number;
  };
  provider?: { name: "claude-code" | "codex" | "none"; model: string | null; signed_in: boolean; detail: string };
  integrations?: { claude_code: boolean; codex: boolean };
  // AEO mode
  mode?: "agent" | "aeo";
  actions?: number; // how many actions the memory holds
  brand?: { name: string; domain: string };
  recent_changes: RecentChange[];
  projects: ProjectSummary[];
}

export interface MemoryList {
  items: MemoryCard[];
  total: number;
}

export type VersionChange = "asserted" | "corrected" | "superseded" | "retracted" | "suppressed";

export interface MemoryVersion {
  version_id: string;
  revision: number;
  statement: string;
  recorded_at: string;
  valid_from: string | null;
  valid_to: string | null;
  change: VersionChange;
  reason: string | null;
}

export interface MemoryDetail {
  memory: MemoryCard;
  versions: MemoryVersion[];
  evidence: Evidence[];
  related: MemoryCard[];
}

export type MutationResult = { ok: true; memory: MemoryCard | null } | { ok: false; error: string };

export type GraphNodeType = "project" | "memory" | "session";
export type GraphEdgeType = "in_project" | "from_session" | "replaced_by" | "related";

export interface GraphNode {
  id: string;
  type: GraphNodeType;
  label: string;
  kind?: Kind;
  status?: Status;
  app?: App;
  // AEO: optional, otherwise joined from /memories
  action?: MemoryAction | null;
  verdict?: Verdict | null;
  speaker?: string | null;
  source_class?: string | null;
  project_id?: string | null;
  weight: number;
  at?: string | null;
}

export interface GraphEdge {
  source: string;
  target: string;
  type: GraphEdgeType;
}

export interface Graph {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export type Lane = "lexical" | "semantic" | "entity" | "temporal" | "predicate" | "recent" | string;

export type RecallItem = MemoryCard & {
  score: number;
  found_by: Lane[];
  tier: string;
  why: string;
  evidence: Evidence[];
};

export interface RecallResult {
  query: string;
  timing_ms: number;
  items: RecallItem[];
  lanes: Array<{ lane: Lane; hits: number }>;
  pack: { markdown: string; tokens: number };
  baseline: { tokens: number; label: string };
  abstained: boolean;
}

export type SessionStatus = "ingested" | "pending" | "failed" | "skipped";

export interface Session {
  session_id: string;
  app: App;
  project_id: string | null;
  project_path: string | null;
  title: string;
  started_at: string | null;
  ended_at: string | null;
  user_turns: number;
  assistant_turns: number;
  raw_tokens: number;
  ingested_at: string | null;
  memories_added: number;
  provider: string | null;
  provider_tokens: number | null;
  engine_label?: string | null;   // AEO: "ChatGPT"
  status: SessionStatus;
  error: string | null;
}

export interface SessionList {
  items: Session[];
  total: number;
}

/** proposed = an agent asked to remember it (approve = remember it, dismiss = drop it) */
export type ReviewState = "quarantined" | "deferred" | "unresolved" | "proposed";

export interface ReviewItem {
  id: string;
  state: ReviewState;
  statement: string;
  reason: string;
  excerpt: string;
  source_class: string;
  occurred_at: string;
  project_id: string | null;
  app: App | null;
}

export interface ReviewList {
  items: ReviewItem[];
}

export type IngestSource = "claude" | "codex" | "all";

export interface IngestRequest {
  source?: IngestSource;   // agent mode
  since_days: number;
  use_model?: boolean;     // agent mode
}

export interface IngestJob {
  job_id: string;
  status: "running" | "done" | "failed";
  done: number;
  total: number;
  current: string | null;
  memories_added: number;
  provider_tokens: number;
  log: string[];
  error: string | null;
}

export interface Health {
  ok: true;
  version: string;
}

/* ---------------- AEO campaigns (docs/aeo-embed.md) */

export interface CampaignMessageVersion {
  statement: string;
  validFrom: string | null;
  validTo: string | null;
  url: string | null;
}

export interface CampaignMessage {
  id: string;
  subject: string;
  statement: string;
  url: string | null;
  validFrom: string | null;
  history: CampaignMessageVersion[];
  phrasings: string[];
  wrong: string[];
}

export interface Campaign {
  id: string;
  name: string;
  goal: string;
  status: string;
  launchedOn: string | null;
  messages: CampaignMessage[];
  promptIds: string[];
  revision: number;
  updatedAt: string | null;
}

export interface TrackedPrompt {
  id: string;
  text: string;
  purpose: string | null;
  active: boolean;
}

export interface CampaignList {
  campaigns: Campaign[];
  prompts: TrackedPrompt[];
}

export type CampaignInput = {
  name: string;
  goal: string;
  status: string;
  launchedOn: string | null;
  promptIds: string[];
  messages: Array<{ id?: string; subject: string; statement: string; url: string | null; validFrom: string | null; phrasings: string[]; wrong: string[] }>;
  revision?: number;
};

/* ---------------- AEO console: actions, impact, value (docs/aeo-embed.md, addendum) */

export type ImpactVerdict = "too_early" | "up" | "down" | "no_change" | "not_enough";
export type ActionKind = "content" | "source" | "fact" | "task" | "publish";
export type ActionStatus = "open" | "planned" | "done" | "declined";

export interface ActionEngine {
  engine: string;
  engine_label: string;
  verdict: ImpactVerdict;
  /** first day of this engine's reading window ("read from <date>" while too early) */
  read_after: string | null;
  read_until?: string | null;
  /** false: the reading is "so far" */
  window_complete?: boolean;
  /** percentage points, target minus control, with its 95% range */
  delta: { value: number; low: number; high: number; method?: "prompts" | "answers" } | null;
  before: number | null;
  after: number | null;
  control_before: number | null;
  control_after: number | null;
  answers: { target: number; control: number };
  cited_url: { before: number; after: number } | null;
}

/** An action as the memory holds it (docs/aeo-embed.md addendum). */
export interface MemoryAction {
  id: string;
  title: string;
  status: string;
  live_at: string | null;
  outcomes: Array<Pick<ActionEngine, "engine" | "engine_label" | "verdict" | "delta"> & Partial<ActionEngine>>;
  value: ActionValue | null;
}

export interface ActionValue {
  visits: { before: number; after: number };
  conversions: { before: number; after: number };
  revenue: { before: number; after: number; currency: string | null };
}

export interface AeoAction {
  id: string;
  title: string;
  kind: ActionKind;
  origin: "opportunity" | "task" | "campaign" | "publish";
  status: ActionStatus;
  history: Array<{ status: string; at: string }>;
  topic: string | null;
  campaign_id: string | null;
  target_url: string | null;
  live_url: string | null;
  live_at: string | null;
  prompts: number;
  engines: ActionEngine[];
  value: ActionValue | null;
  memory_id: string | null;
}

export interface ActionList {
  items: AeoAction[];
  method: { baseline_days: number; window_days: number; lag_days: Record<string, number>; note: string };
}

export interface ActionDetail {
  action: AeoAction;
  weekly: Array<{ week: string; engine: string; target: number | null; control: number | null; n_target: number; n_control: number }>;
  control_prompts: Array<{ id: string; text: string }>;
  target_prompts: Array<{ id: string; text: string }>;
  evidence: Array<{ engine: string; captured_at: string; excerpt: string; answer_id: string | null }>;
}

export interface ValueReport {
  currency: string | null;
  observed: {
    visits: number;
    conversions: number;
    revenue: number;
    by_engine: Array<{ engine: string; engine_label: string; visits: number; conversions: number; revenue: number }>;
    weekly: Array<{ week: string; visits: number; conversions: number; revenue: number }>;
  };
  pipeline: {
    connected: boolean;
    contacts: number;
    deals: number;
    open: number;
    won: number;
    history: Array<{ day: string; contacts: number; deals: number; open: number; won: number }>;
  };
  sources: { pixel: boolean; ga4: boolean; shopify: boolean; hubspot: boolean };
  breakage: { status: "ok" | "drop" | "no_data"; message: string | null };
  notes: string[];
}
