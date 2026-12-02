import { useMemo, useState } from "react";
import type { ProjectSummary, ReviewItem, ReviewState } from "../types";
import { api } from "../api";
import { bumpData, useLoad } from "../lib/hooks";
import { humanize, SOURCE_LABEL } from "../lib/kinds";
import { useConfig } from "../lib/config";
import { useWords } from "../lib/words";
import { fmtAgo } from "../lib/format";
import { PageHeader, ErrorNote } from "../components/PageHeader";
import { AppBadge, ProjectTag } from "../components/Chips";
import { useToast } from "../components/Toasts";
import { DecisionInbox, type Decision } from "../vendor/affectui/decision-inbox-clean";
import { Badge } from "../vendor/affectui/badge-clean";
import { Card } from "../vendor/affectui/card-clean";
import { EmptyState } from "../vendor/affectui/empty-state-clean";
import { Loading, Skeleton } from "../vendor/affectui/skeleton-clean";
import { IconReview } from "../icons";

const STATE: Record<ReviewState, { label: string; tone: "danger" | "warning" | "neutral" | "info"; what: string }> = {
  proposed: { label: "Agent asked to remember", tone: "info", what: "An agent wanted to save this. It is kept only if you approve it." },
  quarantined: { label: "Quarantined", tone: "danger", what: "Instructions from web pages or tools, and claims about you that only you can make." },
  unresolved: { label: "Unresolved", tone: "warning", what: "Not sure enough to save on its own, or at odds with what it already knows." },
  deferred: { label: "Deferred", tone: "neutral", what: "Waiting for more evidence before it is saved." },
};

type Answers = { primary: string; secondary: string; primaryAction: "approve" | "dismiss"; secondaryAction: "approve" | "dismiss" };
// Quarantined items default to Dismiss; the rest default to Approve.
function answers(r: ReviewItem): Answers {
  if (r.state === "quarantined") return { primary: "Dismiss", secondary: "Approve anyway", primaryAction: "dismiss", secondaryAction: "approve" };
  if (r.state === "proposed") return { primary: "Remember it", secondary: "Dismiss", primaryAction: "approve", secondaryAction: "dismiss" };
  return { primary: "Approve", secondary: "Dismiss", primaryAction: "approve", secondaryAction: "dismiss" };
}
const STATE_ORDER: ReviewState[] = ["proposed", "quarantined", "unresolved", "deferred"];
const stateOf = (s: string): ReviewState => (s in STATE ? (s as ReviewState) : "deferred");

const AEO_WHAT: Partial<Record<ReviewState, string>> = {
  quarantined: "Instructions found in pages engines cited. Text from the web never becomes your brand's truth.",
  unresolved: "Claims Memoripy couldn't check against your campaigns on its own.",
  deferred: "Said once, by one engine. Waiting for more answers before it counts.",
};

export function ReviewScreen({ projects }: { projects: ProjectSummary[] }) {
  const config = useConfig();
  const w = useWords();
  const readOnly = !config.canEdit;
  const review = useLoad((s) => api.review(s), "review");
  const toast = useToast();
  const [decided, setDecided] = useState<Record<string, "approve" | "dismiss">>({});
  const projectNames = useMemo(() => Object.fromEntries(projects.map((p) => [p.id, p.name])), [projects]);
  const items = review.data?.items ?? [];

  const decisions = useMemo<Decision[]>(
    () =>
      items.map((r, i) => ({
        id: r.id,
        // a long queue stays scannable: the first three open, the rest fold to one line and open in turn
        collapsed: i >= 3,
        title: r.statement,
        detail: r.reason,
        primary: answers(r).primary,
        secondary: answers(r).secondary,
      })),
    [items],
  );

  const counts = useMemo(() => {
    const c: Record<ReviewState, number> = { proposed: 0, quarantined: 0, unresolved: 0, deferred: 0 };
    for (const r of items) if (!decided[r.id]) c[stateOf(r.state)] += 1;
    return c;
  }, [items, decided]);

  const decide = async (d: Decision, answer: "primary" | "secondary") => {
    const item = items.find((r) => r.id === d.id);
    if (!item) return;
    const a = answers(item);
    const action = answer === "primary" ? a.primaryAction : a.secondaryAction;
    setDecided((s) => ({ ...s, [d.id]: action }));
    try {
      const res = await api.decide(d.id, action);
      if (!res.ok) throw new Error(res.error ?? "Couldn't save that decision.");
      toast(action === "approve" ? (item.state === "proposed" ? "Remembered." : "Approved. It's a memory now.") : "Dismissed. It won't be remembered.");
      bumpData();
    } catch (e) {
      setDecided((s) => {
        const next = { ...s };
        delete next[d.id];
        return next;
      });
      toast((e as Error).message, "error");
    }
  };

  return (
    <div className="page page--review">
      <PageHeader
        title="Review"
        description={
          w.aeo
            ? `Memoripy holds back anything it can't trust instead of saving it. Nothing here counts toward what engines say about ${w.brand} until someone approves it.`
            : "Memoripy holds back anything it can't trust instead of saving it. Nothing here reaches an agent until you approve it."
        }
      />

      <ul className="review-kinds" aria-label="Why items are held back">
        {STATE_ORDER.filter((s) => s !== "proposed" || counts.proposed > 0 || items.some((r) => r.state === "proposed")).map((s) => (
          <li key={s} className="review-kinds__item">
            <div className="review-kinds__top">
              <Badge tone={STATE[s].tone} dot>
                {STATE[s].label}
              </Badge>
              <span className="review-kinds__n">{counts[s]}</span>
            </div>
            <p>{(w.aeo && AEO_WHAT[s]) || STATE[s].what}</p>
          </li>
        ))}
      </ul>

      {review.error && !review.data ? (
        <ErrorNote error={review.error} onRetry={review.reload} />
      ) : !review.data ? (
        <Loading label="Loading review items" className="review-grid">
          <Skeleton height={320} radius={12} />
          <Skeleton height={320} radius={12} />
        </Loading>
      ) : items.length === 0 ? (
        <EmptyState icon={<IconReview />} title="Nothing to review" text="When Memoripy holds something back, it waits here for you." />
      ) : (
        <div className="review-grid">
          {readOnly ? (
            <section className="review-readonly" aria-labelledby="ro-h">
              <h2 id="ro-h" className="section__title">
                {items.length} waiting for an editor
              </h2>
              <p className="muted">You can see what was held back. Someone who can edit this brand approves or dismisses it.</p>
              <ul>
                {items.map((r) => (
                  <li key={r.id}>
                    <span className="review-readonly__statement">{r.statement}</span>
                    <span className="muted">{r.reason}</span>
                  </li>
                ))}
              </ul>
            </section>
          ) : (
            <DecisionInbox decisions={decisions} onDecide={(d, a) => void decide(d, a)} className="review-inbox" />
          )}
          <section className="evidence-list" aria-labelledby="saw-h">
            <h2 id="saw-h" className="section__title">
              {w.aeo ? "Where it came from" : "What the agent saw"}
            </h2>
            <ul>
              {items.map((r) => (
                <Card as="li" key={r.id} className="held" data-decided={decided[r.id] || undefined}>
                  <div className="held__top">
                    {decided[r.id] ? (
                      <Badge tone={decided[r.id] === "approve" ? "success" : "neutral"}>{decided[r.id] === "approve" ? "Approved" : "Dismissed"}</Badge>
                    ) : (
                      <Badge tone={STATE[stateOf(r.state)].tone} dot>
                        {STATE[stateOf(r.state)].label}
                      </Badge>
                    )}
                    <span className="held__src">{humanize(r.source_class, SOURCE_LABEL)}</span>
                    <span className="held__meta">
                      {r.project_id && <ProjectTag id={r.project_id} name={projectNames[r.project_id]} />}
                      <AppBadge app={r.app} />
                      <time dateTime={r.occurred_at}>{fmtAgo(r.occurred_at)}</time>
                    </span>
                  </div>
                  <p className="held__statement">{r.statement}</p>
                  {r.excerpt && r.excerpt.trim() !== r.statement.trim() && (
                    <pre className={`held__excerpt${r.source_class === "web_page" || r.source_class === "tool_output" ? " held__excerpt--external" : ""}`}>{r.excerpt}</pre>
                  )}
                </Card>
              ))}
            </ul>
          </section>
        </div>
      )}
    </div>
  );
}
