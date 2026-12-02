import type { ActionEngine, ImpactVerdict, MemoryAction } from "../types";

/** A full engine reading from GET actions, or the shorter outcome a memory card carries. */
export type Outcome = MemoryAction["outcomes"][number];
import { Badge } from "../vendor/affectui/badge-clean";
import { fmtDate } from "../lib/format";

export const IMPACT_LABEL: Record<ImpactVerdict, string> = {
  up: "Up",
  down: "Down",
  no_change: "No change",
  too_early: "Too early",
  not_enough: "Not enough answers",
};
const TONE: Record<ImpactVerdict, "success" | "danger" | "neutral" | "info"> = {
  up: "success",
  down: "danger",
  no_change: "neutral",
  too_early: "info",
  not_enough: "neutral",
};

export const pp = (n: number) => `${n > 0 ? "+" : n < 0 ? "−" : "±"}${Math.abs(Math.round(n * 10) / 10)}pp`;

/** A small glyph per verdict, so colour is never the only signal. */
export function ImpactGlyph({ verdict, size = 10 }: { verdict: ImpactVerdict; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="-5 -5 10 10" aria-hidden="true" fill="currentColor" stroke="currentColor">
      {verdict === "up" ? (
        <path d="M0-4 4 3H-4Z" stroke="none" />
      ) : verdict === "down" ? (
        <path d="M0 4 4-3H-4Z" stroke="none" />
      ) : verdict === "too_early" ? (
        <g fill="none" strokeWidth="1.4" strokeLinecap="round">
          <circle r="3.6" />
          <path d="M0-1.8V0l1.4 1" />
        </g>
      ) : verdict === "no_change" ? (
        <path d="M-4 0H4" fill="none" strokeWidth="1.8" strokeLinecap="round" />
      ) : (
        <g stroke="none">
          <circle cx="-3" r="1" />
          <circle r="1" />
          <circle cx="3" r="1" />
        </g>
      )}
    </svg>
  );
}

/** "ChatGPT ▲ +12pp", "Gemini ◷ too early · reads 9 Dec" */
export function ImpactBadge({ e, withEngine = true }: { e: Outcome; withEngine?: boolean }) {
  const soFar = e.window_complete === false && e.verdict !== "too_early" ? " so far" : "";
  const text =
    e.verdict === "up" || e.verdict === "down"
      ? `${e.delta ? pp(e.delta.value) : IMPACT_LABEL[e.verdict]}${soFar}`
      : e.verdict === "too_early"
        ? `Too early${e.read_after ? ` · read from ${fmtDate(e.read_after, { day: "numeric", month: "short" })}` : ""}`
        : e.verdict === "no_change"
          ? `${e.delta ? `No change (${pp(e.delta.value)})` : "No change"}${soFar}`
          : "Not enough answers";
  const title =
    e.delta && (e.verdict === "up" || e.verdict === "down" || e.verdict === "no_change")
      ? `${e.engine_label}: ${pp(e.delta.value)} against control, 95% range ${pp(e.delta.low)} to ${pp(e.delta.high)}${
          e.delta.method ? ` (by ${e.delta.method})` : ""
        }${soFar ? `, window not complete${e.read_until ? ` until ${fmtDate(e.read_until)}` : ""}` : ""}`
      : `${e.engine_label}: ${IMPACT_LABEL[e.verdict]}`;
  return (
    <Badge tone={TONE[e.verdict]} icon={<ImpactGlyph verdict={e.verdict} />} title={title}>
      {withEngine ? `${e.engine_label} ${/^[+−±]/.test(text) ? text : text.charAt(0).toLowerCase() + text.slice(1)}` : text}
    </Badge>
  );
}

/** The best single outcome of an action, for the map and compact lists. */
export function bestImpact(engines: Outcome[]): { verdict: ImpactVerdict | null; delta: number | null } {
  const up = engines.filter((e) => e.verdict === "up" && e.delta).sort((a, b) => b.delta!.value - a.delta!.value)[0];
  if (up) return { verdict: "up", delta: up.delta!.value };
  const down = engines.find((e) => e.verdict === "down");
  if (down) return { verdict: "down", delta: down.delta?.value ?? null };
  if (engines.some((e) => e.verdict === "too_early")) return { verdict: "too_early", delta: null };
  if (engines.some((e) => e.verdict === "no_change")) return { verdict: "no_change", delta: null };
  if (engines.length) return { verdict: "not_enough", delta: null };
  return { verdict: null, delta: null };
}

/** Delta with its interval on a shared axis centred on zero: a dot and a whisker. */
export function IntervalBar({ delta, range = 25 }: { delta: ActionEngine["delta"]; range?: number }) {
  if (!delta) return <span className="interval interval--none" aria-hidden="true" />;
  const pos = (v: number) => `${50 + (Math.max(-range, Math.min(range, v)) / range) * 50}%`;
  const crosses = delta.low <= 0 && delta.high >= 0;
  return (
    <span className={`interval${crosses ? " interval--zero" : delta.value > 0 ? " interval--up" : " interval--down"}`} aria-hidden="true">
      <span className="interval__axis" />
      <span className="interval__zero" />
      <span className="interval__whisker" style={{ left: pos(delta.low), right: `calc(100% - ${pos(delta.high)})` }} />
      <span className="interval__dot" style={{ left: pos(delta.value) }} />
    </span>
  );
}
