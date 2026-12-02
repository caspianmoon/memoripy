import type { App, Kind, Status, Verdict } from "../types";

// Categorical slots in fixed order (validated: adjacent CVD ΔE ≥ 10, normal-vision ΔE ≥ 20 in both modes).
// Colors live in styles.css as --kind-<name>, light and dark steps; "other" is neutral gray.
export const KINDS: Kind[] = [
  "constraint",
  "preference",
  "decision",
  "fact",
  "procedure",
  "event",
  "lesson",
  "relationship",
  "other",
];

export const KIND_LABEL: Record<Kind, string> = {
  constraint: "Constraint",
  preference: "Preference",
  decision: "Decision",
  fact: "Fact",
  procedure: "Procedure",
  event: "Event",
  lesson: "Lesson",
  relationship: "Relationship",
  other: "Other",
};

export const KIND_HINT: Record<Kind, string> = {
  constraint: "Rules an agent must follow",
  preference: "How you like things done",
  decision: "Choices made, with their reasons",
  fact: "What is true right now",
  procedure: "How to do a task, step by step",
  event: "Something that happened",
  lesson: "What went wrong, and how to avoid it",
  relationship: "Who or what connects to what",
  other: "Everything else",
};

export const kindVar = (kind: Kind | undefined | null) => `var(--kind-${kind ?? "other"})`;

export const STATUS_LABEL: Record<Status, string> = {
  active: "Active",
  superseded: "Replaced",
  retracted: "Forgotten",
  suppressed: "Hidden",
  pending: "Pending",
};

export const APP_LABEL: Record<string, string> = {
  "claude-code": "Claude Code",
  codex: "Codex",
  manual: "Manual",
};

/** AEO engines (the host's engine ids); `engine_label` from the API wins when present. */
export const ENGINE_LABEL: Record<string, string> = {
  chatgpt: "ChatGPT",
  gemini: "Gemini",
  perplexity: "Perplexity",
  perplexity_ui: "Perplexity",
  claude: "Claude",
  copilot: "Copilot",
  overview: "Google AI Overviews",
  google: "Google AI Mode",
  grok: "Grok",
  deepseek: "DeepSeek",
  meta: "Meta AI",
};

export function appLabel(app: App | null | undefined, label?: string | null): string {
  if (label) return label;
  if (!app) return "—";
  return APP_LABEL[app] ?? ENGINE_LABEL[app] ?? humanize(app);
}

export const VERDICT_LABEL: Record<Verdict, string> = { current: "Current", outdated: "Outdated", wrong: "Wrong" };
export const VERDICT_HINT: Record<Verdict | "none", string> = {
  current: "Matches the campaign's truth",
  outdated: "Matches an older version of the truth",
  wrong: "Contradicts the truth",
  none: "No campaign message covers it",
};
export const verdictVar = (v: Verdict | null | undefined) => `var(--verdict-${v ?? "none"})`;

/** AEO: the brand's own facts (truth) as opposed to what an engine said (claims). */
export const isActionCard = (c: { action?: unknown } | null | undefined) => !!c && !!c.action;
export const isTruthCard = (c: { source_class?: string | null; speaker?: string | null; action?: unknown } | null | undefined) =>
  !!c && !c.action && (c.source_class === "owner_configuration" || (!c.speaker && c.source_class !== "external_content"));
/** an engine's claim about the brand (not the brand's truth, not a host action) */
export const isClaimCard = (c: { source_class?: string | null; speaker?: string | null; action?: unknown } | null | undefined) =>
  !!c && !c.action && !isTruthCard(c);

export const LANE_LABEL: Record<string, string> = {
  lexical: "Lexical",
  semantic: "Semantic",
  entity: "Entity",
  temporal: "Temporal",
  predicate: "Predicate",
  recent: "Recent",
};

export const TRUST_LABEL: Record<string, string> = {
  owner_configured: "Set by the brand",
  user_stated: "You said it",
  assistant_stated: "Assistant said it",
  external: "External source",
  tool_output: "Tool output",
  inferred: "Inferred",
};

export const SOURCE_LABEL: Record<string, string> = {
  owner_message: "Your message",
  assistant_message: "Assistant message",
  tool_output: "Tool output",
  web_page: "Web page",
  file: "File",
  manual: "Added by hand",
  agent_request: "Agent request",
  owner_configuration: "Brand truth",
  external_content: "Engine answer",
};

export const MODALITY_LABEL: Record<string, string> = {
  must: "Must",
  must_not: "Must not",
  prefer: "Prefer",
  avoid: "Avoid",
  asserted: "Stated",
  observed: "Observed",
};

export function humanize(value: string | null | undefined, table?: Record<string, string>): string {
  if (!value) return "—";
  if (table && table[value]) return table[value];
  const s = value.replace(/[_-]+/g, " ").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}
