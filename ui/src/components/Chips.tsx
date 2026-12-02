import type { App, Kind, Status, Verdict } from "../types";
import { Badge } from "../vendor/affectui/badge-clean";
import { KIND_LABEL, STATUS_LABEL, VERDICT_HINT, VERDICT_LABEL, appLabel, kindVar } from "../lib/kinds";

/** Kind identity: a colored dot (the color carries identity) and the name in text ink. */
export function KindChip({ kind, size = "sm" }: { kind: Kind; size?: "sm" | "md" }) {
  return (
    <span className={`kind-chip kind-chip--${size}`}>
      <span className="kind-dot" style={{ background: kindVar(kind) }} aria-hidden="true" />
      {KIND_LABEL[kind]}
    </span>
  );
}

export function KindDot({ kind, size = 8 }: { kind: Kind | null | undefined; size?: number }) {
  return <span className="kind-dot" style={{ background: kindVar(kind), width: size, height: size }} aria-hidden="true" />;
}

const STATUS_TONE: Record<Status, "success" | "neutral" | "danger" | "warning" | "info"> = {
  active: "success",
  superseded: "neutral",
  retracted: "danger",
  suppressed: "neutral",
  pending: "warning",
};

export function StatusBadge({ status }: { status: Status }) {
  return (
    <Badge tone={STATUS_TONE[status]} dot={status === "active"}>
      {STATUS_LABEL[status]}
    </Badge>
  );
}

/** Small generic glyphs per app (not product logos). */
function AppGlyph({ app }: { app: App }) {
  if (app === "codex")
    return (
      <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.3">
        <path d="M6 1.2 10.2 3.6v4.8L6 10.8 1.8 8.4V3.6Z" />
      </svg>
    );
  if (app !== "manual" && app !== "codex" && app !== "claude-code")
    // an AI engine (AEO): a speech bubble
    return (
      <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round">
        <path d="M2 2.6h8v5.2H5.6L3.4 9.8V7.8H2Z" />
      </svg>
    );
  if (app === "claude-code")
    return (
      <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round">
        <path d="M6 1.5v9M1.5 6h9M2.8 2.8l6.4 6.4M9.2 2.8 2.8 9.2" />
      </svg>
    );
  return (
    <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.3">
      <circle cx="6" cy="6" r="4" />
    </svg>
  );
}

export function AppBadge({ app, label, size = "sm" }: { app: App | null | undefined; label?: string | null; size?: "sm" | "md" }) {
  if (!app && !label) return null;
  return (
    <Badge size={size} icon={<AppGlyph app={app ?? "engine"} />}>
      {appLabel(app, label)}
    </Badge>
  );
}

/** AEO verdict: the color is a status, so it always comes with a shape and a word. */
export function VerdictShape({ verdict, size = 12 }: { verdict: Verdict | null | undefined; size?: number }) {
  const fill = `var(--verdict-${verdict ?? "none"})`;
  return (
    <svg width={size} height={size} viewBox="-6 -6 12 12" aria-hidden="true" className="verdict-shape">
      {verdict === "current" ? (
        <circle r={4.6} style={{ fill }} />
      ) : verdict === "outdated" ? (
        <rect x={-4.2} y={-4.2} width={8.4} height={8.4} rx={1.4} style={{ fill }} />
      ) : verdict === "wrong" ? (
        <path d="M-4.4-2.6-2.6-4.4 0-1.8 2.6-4.4 4.4-2.6 1.8 0 4.4 2.6 2.6 4.4 0 1.8-2.6 4.4-4.4 2.6-1.8 0Z" style={{ fill }} />
      ) : (
        <circle r={4} style={{ fill: "none", stroke: fill, strokeWidth: 1.6 }} />
      )}
    </svg>
  );
}

const VERDICT_TONE: Record<Verdict, "success" | "warning" | "danger"> = { current: "success", outdated: "warning", wrong: "danger" };

export function VerdictBadge({ verdict }: { verdict: Verdict | null | undefined }) {
  if (!verdict) return <Badge title={VERDICT_HINT.none}>No verdict</Badge>;
  return (
    <Badge tone={VERDICT_TONE[verdict]} icon={<VerdictShape verdict={verdict} size={10} />} title={VERDICT_HINT[verdict]}>
      {VERDICT_LABEL[verdict]}
    </Badge>
  );
}

export function TruthBadge() {
  return (
    <Badge tone="purple" icon={<TruthShape size={10} />} title="The brand's own fact, set in a campaign">
      Truth
    </Badge>
  );
}

export function TruthShape({ size = 12 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="-6 -6 12 12" aria-hidden="true">
      <path d="M0-5.2 4.5-2.6v5.2L0 5.2-4.5 2.6v-5.2Z" style={{ fill: "var(--truth-fill)", stroke: "var(--truth-ring)", strokeWidth: 1.4 }} />
    </svg>
  );
}

export function ProjectTag({ id, name, none = "Everywhere" }: { id: string | null | undefined; name?: string; none?: string }) {
  if (!id) return <span className="project-tag project-tag--personal">{none}</span>;
  return <span className="project-tag">{name ?? id}</span>;
}
