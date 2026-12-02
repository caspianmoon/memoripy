import { useEffect, useRef, useState, type RefObject } from "react";
import type { Evidence, MemoryCard, MemoryDetail, MemoryVersion, Session, Verdict, VersionChange } from "../types";
import { api } from "../api";
import { useLoad } from "../lib/hooks";
import { appLabel, humanize, isClaimCard, isTruthCard, MODALITY_LABEL, SOURCE_LABEL, TRUST_LABEL } from "../lib/kinds";
import { navigate } from "../lib/router";
import { ImpactBadge } from "../components/Impact";
import { Badge } from "../vendor/affectui/badge-clean";
import { useConfig } from "../lib/config";
import { useWords } from "../lib/words";
import { fmtDate, fmtDateTime } from "../lib/format";
import { wordDiff } from "../lib/diff";
import { Button } from "../vendor/affectui/button-clean";
import { Dialog, AlertDialog } from "../vendor/affectui/dialog-clean";
import { TextField } from "../vendor/affectui/text-field-clean";
import { ScrollArea } from "../vendor/affectui/scroll-area-clean";
import { Loading, Skeleton } from "../vendor/affectui/skeleton-clean";
import { Tooltip } from "../vendor/affectui/tooltip-clean";
import { AppBadge, KindChip, KindDot, ProjectTag, StatusBadge, TruthBadge, TruthShape, VerdictBadge, VerdictShape } from "../components/Chips";
import { useToast } from "../components/Toasts";
import { ErrorNote } from "../components/PageHeader";
import { IconArrowRight, IconClose, IconHistory, IconLink, IconPencil, IconQuote, IconTrash } from "../icons";

const CHANGE_LABEL: Record<VersionChange, string> = {
  asserted: "Learned",
  corrected: "Corrected",
  superseded: "Replaced",
  retracted: "Forgotten",
  suppressed: "Hidden",
};

type AeoContext = { cards: MemoryCard[]; sessionById: Map<string, Session> };

type Props = {
  id: string;
  projectNames: Record<string, string>;
  replacedBy: string | null;
  replaces: string[];
  /** The whole replacement chain this memory is part of, oldest first (from the map's replaced_by edges) */
  chain: MemoryCard[];
  /** AEO: every fact and claim in scope (to find the truth a claim was compared with), and the answers */
  aeo: AeoContext | null;
  onClose: () => void;
  onSelect: (id: string) => void;
  onChanged: () => void;
};

export function MemoryPanel({ id, projectNames, replacedBy, replaces, chain, aeo, onClose, onSelect, onChanged }: Props) {
  const [nonce, setNonce] = useState(0);
  const detail = useLoad((s) => api.memory(id, s), `${id}:${nonce}`);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const shown = detail.data && detail.data.memory.memory_id === id ? detail.data : null;

  useEffect(() => {
    if (shown) headingRef.current?.focus({ preventScroll: true });
  }, [shown?.memory.memory_id]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <aside className="panel" aria-label="Memory details" onKeyDown={(e) => e.key === "Escape" && onClose()}>
      <div className="panel__bar">
        <span className="panel__eyebrow">{shown?.memory.action ? "Action" : aeo ? "Fact or claim" : "Memory"}</span>
        <Tooltip content="Close" side="left">
          <button type="button" className="icon-btn" aria-label="Close details" onClick={onClose}>
            <IconClose />
          </button>
        </Tooltip>
      </div>
      <ScrollArea className="panel__scroll" fade aria-label="Memory details">
        <div className="panel__body">
          {detail.error && !shown ? (
            <ErrorNote error={detail.error} onRetry={detail.reload} />
          ) : !shown ? (
            <PanelSkeleton />
          ) : (
            <PanelBody
              d={shown}
              headingRef={headingRef}
              projectNames={projectNames}
              replacedBy={replacedBy}
              replaces={replaces}
              chain={chain}
              aeo={aeo}
              onSelect={onSelect}
              onChanged={() => {
                setNonce((n) => n + 1);
                onChanged();
              }}
            />
          )}
        </div>
      </ScrollArea>
    </aside>
  );
}

function PanelBody({
  d,
  headingRef,
  projectNames,
  replacedBy,
  replaces,
  chain,
  aeo,
  onSelect,
  onChanged,
}: {
  aeo: AeoContext | null;
  d: MemoryDetail;
  headingRef: RefObject<HTMLHeadingElement | null>;
  projectNames: Record<string, string>;
  replacedBy: string | null;
  replaces: string[];
  chain: MemoryCard[];
  onSelect: (id: string) => void;
  onChanged: () => void;
}) {
  const m = d.memory;
  const toast = useToast();
  const config = useConfig();
  const w = useWords();
  const isTruth = !!aeo && isTruthCard(m);
  const isClaim = !!aeo && isClaimCard(m);
  const engine = isClaim ? (m.speaker ?? appLabel(m.app)) : null;
  const truthCard = isClaim
    ? (aeo!.cards.find((c) => isTruthCard(c) && m.message_id && c.message_id === m.message_id && c.status === "active") ?? d.related.find((c) => isTruthCard(c)))
    : undefined;
  const claims = isTruth && m.message_id ? aeo!.cards.filter((c) => !isTruthCard(c) && c.message_id === m.message_id && c.status === "active") : [];
  const [correcting, setCorrecting] = useState(false);
  const [draft, setDraft] = useState(m.statement);
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const editable = config.canEdit && (m.status === "active" || m.status === "pending");
  const replacement = replacedBy ? d.related.find((r) => r.memory_id === replacedBy) ?? chain.find((c) => c.memory_id === replacedBy) : undefined;
  const older = d.related.filter((r) => replaces.includes(r.memory_id));
  const rest = d.related.filter((r) => r.memory_id !== replacedBy && !replaces.includes(r.memory_id));

  const saveCorrection = async () => {
    const statement = draft.trim();
    if (!statement) {
      setErr("Write what is true now.");
      return;
    }
    if (statement === m.statement) {
      setCorrecting(false);
      return;
    }
    setSaving(true);
    setErr(null);
    try {
      const res = await api.correct(m.memory_id, statement);
      if (!res.ok) {
        setErr(res.error);
        return;
      }
      setCorrecting(false);
      toast("Corrected. The old wording stays in its history.");
      onChanged();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const forget = async () => {
    const res = await api.forget(m.memory_id);
    if (!res.ok) {
      toast(res.error, "error");
      throw new Error(res.error);
    }
    toast(aeo ? "Forgotten." : "Forgotten. Agents won't get it any more.");
    onChanged();
  };

  if (m.action) return <ActionMemory d={d} headingRef={headingRef} projectNames={projectNames} />;

  return (
    <>
      <div className="panel__chips">
        {isTruth ? (
          <TruthBadge />
        ) : isClaim ? (
          <>
            <VerdictBadge verdict={m.verdict} />
            <AppBadge app={m.app} label={engine} size="md" />
          </>
        ) : (
          <KindChip kind={m.kind} size="md" />
        )}
        <StatusBadge status={m.status} />
        {m.revision > 1 && <span className="panel__rev">Revision {m.revision}</span>}
      </div>
      {aeo && <p className="panel__lead">{isClaim ? `What ${engine} says about ${w.brand}` : `${w.brand}'s fact`}</p>}
      <h2 className="panel__statement" ref={headingRef} tabIndex={-1}>
        {m.statement}
      </h2>

      {replacement && (
        <button type="button" className="replaced-by" onClick={() => onSelect(replacement.memory_id)}>
          <span className="replaced-by__label">
            <IconHistory /> Replaced by
          </span>
          <span className="replaced-by__text">{replacement.statement}</span>
          <IconArrowRight />
        </button>
      )}

      <dl className="facts">
        <div>
          <dt>Confidence</dt>
          <dd>
            <span className="conf">
              <span className="conf__track" aria-hidden="true">
                <span className="conf__bar" style={{ width: `${Math.round(m.confidence * 100)}%` }} />
              </span>
              {Math.round(m.confidence * 100)}%
            </span>
          </dd>
        </div>
        {aeo ? (
          <div>
            <dt>Source</dt>
            <dd>{isClaim ? `${engine}'s answer` : humanize(m.source_class, SOURCE_LABEL)}</dd>
          </div>
        ) : (
          <>
            <div>
              <dt>Says</dt>
              <dd>{humanize(m.modality, MODALITY_LABEL)}</dd>
            </div>
            <div>
              <dt>Source</dt>
              <dd>{humanize(m.trust, TRUST_LABEL)}</dd>
            </div>
          </>
        )}
        <div>
          <dt>{aeo ? "Campaign" : "Applies to"}</dt>
          <dd className="facts__tags">
            {m.project_ids.length === 0 ? (
              <ProjectTag id={null} none={w.everywhere} />
            ) : (
              m.project_ids.map((p) => <ProjectTag key={p} id={p} name={projectNames[p]} />)
            )}
          </dd>
        </div>
        <div>
          <dt>{isClaim ? "Said since" : "True since"}</dt>
          <dd>
            {fmtDate(m.valid_from)}
            {m.valid_to ? <> until {fmtDate(m.valid_to)}</> : null}
          </dd>
        </div>
        {!aeo && (
          <div>
            <dt>First seen in</dt>
            <dd>{m.app ? <AppBadge app={m.app} /> : "—"}</dd>
          </div>
        )}
      </dl>

      {editable && (
        <div className="panel__actions">
          {!isClaim && (
          <Dialog
            open={correcting}
            onOpenChange={(o) => {
              setCorrecting(o);
              if (o) {
                setDraft(m.statement);
                setErr(null);
              }
            }}
            trigger={
              <Button variant="secondary" size="sm" icon={<IconPencil />}>
                Correct
              </Button>
            }
            title="Correct this memory"
            description="Write what is true now. The old wording is kept in the history, and agents get the new one from their next session."
            footer={
              <>
                <Button variant="secondary" onClick={() => setCorrecting(false)}>
                  Cancel
                </Button>
                <Button loading={saving} onClick={saveCorrection}>
                  Save correction
                </Button>
              </>
            }
          >
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void saveCorrection();
              }}
            >
              <TextField label={aeo ? "Fact" : "Memory"} value={draft} onChange={(e) => setDraft(e.target.value)} error={err ?? undefined} maxLength={600} data-autofocus />
            </form>
          </Dialog>
          )}
          <AlertDialog
            trigger={
              <Button variant="destructive" size="sm" icon={<IconTrash />}>
                Forget
              </Button>
            }
            title={isClaim ? "Forget this claim?" : aeo ? "Forget this fact?" : "Forget this memory?"}
            description={
              isClaim
                ? `It stops counting toward ${engine}'s results. The answer it came from stays, so you can see what was forgotten and when.`
                : "Agents stop getting it straight away. Its history and evidence stay in the store, so you can see what was forgotten and when."
            }
            confirmLabel="Forget"
            cancelLabel="Keep it"
            danger
            onConfirm={forget}
          />
        </div>
      )}

      {isClaim && (
        <section className="panel__section" aria-labelledby="cmp-h">
          <h3 id="cmp-h" className="panel__h">
            <TruthShape /> Compared with
          </h3>
          {truthCard ? (
            <button type="button" className="truth-card" onClick={() => onSelect(truthCard.memory_id)}>
              <span className="truth-card__top">
                <TruthBadge />
                <span className="truth-card__since">since {fmtDate(truthCard.valid_from)}</span>
              </span>
              <span className="truth-card__text">{truthCard.statement}</span>
              <span className="truth-card__verdict">{verdictSentence(m.verdict ?? null, engine ?? "This engine")}</span>
            </button>
          ) : (
            <p className="muted">No campaign message covers this claim, so it has no verdict.</p>
          )}
        </section>
      )}

      {isTruth && (
        <section className="panel__section" aria-labelledby="eng-h">
          <h3 id="eng-h" className="panel__h">
            <IconLink /> What engines say <span className="panel__count">{claims.length}</span>
          </h3>
          {claims.length === 0 ? (
            <p className="muted">No engine has said anything about this yet.</p>
          ) : (
            <ul className="related">
              {claims.map((c) => (
                <li key={c.memory_id}>
                  <button type="button" className="related__row related__row--claim" onClick={() => onSelect(c.memory_id)}>
                    <VerdictShape verdict={c.verdict} />
                    <span className="related__engine">{c.speaker ?? appLabel(c.app)}</span>
                    <span className="related__text">{c.statement}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}

      <section className="panel__section" aria-labelledby="hist-h">
        <h3 id="hist-h" className="panel__h">
          <IconHistory /> {isClaim ? `How ${engine}'s answer changed` : "History"}
          {chain.length > 1 && <span className="panel__count">{chain.length} versions</span>}
        </h3>
        <Timeline entries={timelineEntries(m, d.versions, chain, isClaim ? "claim" : isTruth ? "truth" : "memory")} onSelect={onSelect} />
      </section>

      <section className="panel__section" aria-labelledby="ev-h">
        <h3 id="ev-h" className="panel__h">
          <IconQuote /> {isClaim ? "From the answer" : "Evidence"} <span className="panel__count">{d.evidence.length}</span>
        </h3>
        {d.evidence.length === 0 ? (
          <p className="muted">No quote stored for this memory.</p>
        ) : (
          <ul className="quotes">
            {d.evidence.map((e) => (
              <Quote key={e.evidence_id} e={e} projectNames={projectNames} engine={engine} prompt={e.session_id ? aeo?.sessionById.get(e.session_id)?.title : undefined} />
            ))}
          </ul>
        )}
      </section>

      {(older.length > 0 || rest.length > 0) && (
        <section className="panel__section" aria-labelledby="rel-h">
          <h3 id="rel-h" className="panel__h">
            <IconLink /> Related
          </h3>
          <ul className="related">
            {[...older, ...rest].map((r) => (
              <RelatedRow key={r.memory_id} card={r} note={replaces.includes(r.memory_id) ? "Replaced by this" : null} onSelect={onSelect} aeo={!!aeo} />
            ))}
          </ul>
        </section>
      )}

      <p className="panel__id">
        <code>{m.memory_id}</code>
        {m.session_id && (
          <>
            {" "}
            · session <code title={m.session_id}>{m.session_id.slice(0, 13)}…</code>
          </>
        )}
      </p>
    </>
  );
}

type Entry = {
  key: string;
  label: string;
  change: VersionChange | "earlier" | "later";
  at: string;
  statement: string;
  reason: string | null;
  validFrom: string | null;
  validTo: string | null;
  /** set when the entry is another memory in the chain – it opens on click */
  memoryId?: string;
  current: boolean;
};

/**
 * One timeline, oldest first: the memories this one replaced, its own versions, then what replaced it.
 * A newer fact superseding an older one is two memories joined by a replaced_by edge; this puts them back in one story.
 */
function timelineEntries(m: MemoryCard, versions: MemoryVersion[], chain: MemoryCard[], what: "memory" | "claim" | "truth" | "action" = "memory"): Entry[] {
  const label = (c: VersionChange) =>
    what === "claim" && c === "asserted"
      ? "Said"
      : what === "truth" && c === "asserted"
        ? "Set"
        : what === "truth" && c === "corrected"
          ? "Updated"
          : what === "action" && c === "asserted"
            ? "Started"
            : what === "action"
              ? "Update"
              : CHANGE_LABEL[c];
  const own: Entry[] = versions.map((v, i) => ({
    key: v.version_id,
    label: label(v.change),
    change: v.change,
    at: v.recorded_at,
    statement: v.statement,
    reason: v.reason,
    validFrom: v.valid_from,
    validTo: v.valid_to,
    current: i === versions.length - 1 && m.status === "active",
  }));
  const idx = chain.findIndex((c) => c.memory_id === m.memory_id);
  if (idx < 0 || chain.length < 2) return own;
  const before: Entry[] = chain.slice(0, idx).map((c) => ({
    key: c.memory_id,
    label: what === "claim" ? "Said before" : "Earlier",
    change: "earlier",
    at: c.valid_from ?? "",
    statement: c.statement,
    reason: c.valid_to ? `Replaced on ${fmtDate(c.valid_to)}` : null,
    validFrom: c.valid_from,
    validTo: c.valid_to,
    memoryId: c.memory_id,
    current: false,
  }));
  const after: Entry[] = chain.slice(idx + 1).map((c, i, arr) => ({
    key: c.memory_id,
    label: "Replaced by",
    change: "later",
    at: c.valid_from ?? "",
    statement: c.statement,
    reason: null,
    validFrom: c.valid_from,
    validTo: c.valid_to,
    memoryId: c.memory_id,
    current: i === arr.length - 1 && c.status === "active",
  }));
  return [...before, ...own, ...after];
}

/** Word diffs only help when two statements share most of their words. */
function similar(a: string, b: string) {
  const wa = new Set(a.toLowerCase().split(/\W+/).filter(Boolean));
  const wb = b.toLowerCase().split(/\W+/).filter(Boolean);
  if (!wa.size || !wb.length) return false;
  const shared = wb.filter((w) => wa.has(w)).length;
  return shared / Math.max(wa.size, wb.length) >= 0.4;
}

function Timeline({ entries, onSelect }: { entries: Entry[]; onSelect: (id: string) => void }) {
  return (
    <ol className="timeline">
      {entries.map((v, i) => {
        const prev = i > 0 ? entries[i - 1] : null;
        const showDiff = prev && prev.statement !== v.statement && similar(prev.statement, v.statement);
        const old = v.change === "earlier" || v.change === "superseded" || v.change === "retracted";
        const text = showDiff
          ? wordDiff(prev!.statement, v.statement).map((p, j) =>
              p.type === "same" ? <span key={j}>{p.text}</span> : p.type === "added" ? <ins key={j}>{p.text}</ins> : <del key={j}>{p.text}</del>,
            )
          : old
            ? <span className="is-struck">{v.statement}</span>
            : v.statement;
        return (
          <li key={v.key} className={`timeline__item timeline__item--${v.change}${v.current ? " is-current" : ""}${v.memoryId ? " is-other" : ""}`}>
            <span className="timeline__dot" aria-hidden="true" />
            <div className="timeline__head">
              <span className="timeline__what">{v.label}</span>
              {v.at && (
                <time dateTime={v.at} title={fmtDateTime(v.at)}>
                  {fmtDate(v.at)}
                </time>
              )}
            </div>
            {v.memoryId ? (
              <button type="button" className="timeline__text timeline__link" onClick={() => onSelect(v.memoryId!)}>
                {text}
              </button>
            ) : (
              <p className="timeline__text">{text}</p>
            )}
            {v.reason && <p className="timeline__reason">{v.reason}</p>}
            {(v.validFrom || v.validTo) && (
              <p className="timeline__valid">
                {v.validFrom ? `True from ${fmtDate(v.validFrom)}` : "True"}
                {v.validTo ? ` to ${fmtDate(v.validTo)}` : v.current ? " · current" : ""}
              </p>
            )}
          </li>
        );
      })}
    </ol>
  );
}

function Quote({ e, projectNames, engine, prompt }: { e: Evidence; projectNames: Record<string, string>; engine?: string | null; prompt?: string }) {
  const span = e.span && e.span[0] >= 0 && e.span[1] <= e.excerpt.length && e.span[1] > e.span[0] ? e.span : null;
  return (
    <li className="quote">
      <blockquote className="quote__text">
        {span ? (
          <>
            {e.excerpt.slice(0, span[0])}
            <mark>{e.excerpt.slice(span[0], span[1])}</mark>
            {e.excerpt.slice(span[1])}
          </>
        ) : (
          e.excerpt
        )}
      </blockquote>
      <div className="quote__meta">
        <span className="quote__who">{engine ?? speakerName(e.speaker)}</span>
        {prompt ? <span className="quote__prompt">asked “{prompt}”</span> : <span>{humanize(e.source_class, SOURCE_LABEL)}</span>}
        {e.project_id && <ProjectTag id={e.project_id} name={projectNames[e.project_id]} />}
        {!engine && <AppBadge app={e.app} />}
        <time dateTime={e.occurred_at}>{fmtDate(e.occurred_at)}</time>
      </div>
    </li>
  );
}

const ACTION_STATUS: Record<string, string> = { open: "Open", planned: "Planned", done: "Done", declined: "Declined" };

/** A the host action held in memory: each new outcome is a new version, so its history is the action's progress. */
function ActionMemory({ d, headingRef, projectNames }: { d: MemoryDetail; headingRef: RefObject<HTMLHeadingElement | null>; projectNames: Record<string, string> }) {
  const m = d.memory;
  const act = m.action!;
  const money = (v: number, c: string | null) => {
    try {
      return c ? new Intl.NumberFormat("en", { style: "currency", currency: c, maximumFractionDigits: 0 }).format(v) : String(v);
    } catch {
      return String(v);
    }
  };
  return (
    <>
      <div className="panel__chips">
        <Badge tone="info">Action</Badge>
        <Badge tone={act.status === "done" ? "success" : act.status === "planned" ? "warning" : "neutral"}>{ACTION_STATUS[act.status] ?? act.status}</Badge>
        <span className="panel__rev">{act.live_at ? `Live since ${fmtDate(act.live_at)}` : "Not live yet"}</span>
      </div>
      <h2 className="panel__statement" ref={headingRef} tabIndex={-1}>
        {act.title}
      </h2>
      <div className="panel__actions">
        <Button variant="secondary" size="sm" icon={<IconArrowRight />} onClick={() => navigate("actions", { action: act.id })}>
          Open in Actions
        </Button>
      </div>

      <dl className="facts">
        <div>
          <dt>Recorded by</dt>
          <dd>{m.speaker ?? "Host app"}</dd>
        </div>
        <div>
          <dt>Hub</dt>
          <dd className="facts__tags">
            {m.project_ids.map((p) => (
              <ProjectTag key={p} id={p} name={projectNames[p] ?? (p.startsWith("topic-") ? p.slice(6).replace(/-/g, " ") : p)} />
            ))}
          </dd>
        </div>
      </dl>

      <section className="panel__section" aria-labelledby="out-h">
        <h3 id="out-h" className="panel__h">
          Results by engine <span className="panel__count">{act.outcomes.length}</span>
        </h3>
        {act.outcomes.length === 0 ? (
          <p className="muted">No readings yet. Each engine is read once the change is live and its lag window has passed.</p>
        ) : (
          <div className="outcomes">
            {act.outcomes.map((o) => (
              <ImpactBadge key={o.engine} e={o} />
            ))}
          </div>
        )}
      </section>

      {act.value && (
        <section className="panel__section" aria-labelledby="val-h">
          <h3 id="val-h" className="panel__h">
            On the live page <span className="panel__count">tracked AI visits, a floor</span>
          </h3>
          <dl className="before-after">
            <div>
              <dt>AI visits</dt>
              <dd>
                <span className="muted">{act.value.visits.before}</span> → <strong>{act.value.visits.after}</strong>
              </dd>
            </div>
            <div>
              <dt>Conversions</dt>
              <dd>
                <span className="muted">{act.value.conversions.before}</span> → <strong>{act.value.conversions.after}</strong>
              </dd>
            </div>
            <div>
              <dt>Revenue</dt>
              <dd>
                <span className="muted">{money(act.value.revenue.before, act.value.revenue.currency)}</span> →{" "}
                <strong>{money(act.value.revenue.after, act.value.revenue.currency)}</strong>
              </dd>
            </div>
          </dl>
        </section>
      )}

      <section className="panel__section" aria-labelledby="prog-h">
        <h3 id="prog-h" className="panel__h">
          <IconHistory /> Progress <span className="panel__count">{d.versions.length} {d.versions.length === 1 ? "entry" : "entries"}</span>
        </h3>
        <Timeline entries={timelineEntries(m, d.versions, [], "action")} onSelect={() => {}} />
      </section>

      <p className="panel__id">
        <code>{m.memory_id}</code> · action <code>{act.id}</code>
      </p>
    </>
  );
}

function verdictSentence(v: Verdict | null, engine: string) {
  if (v === "current") return `${engine} matches it.`;
  if (v === "outdated") return `${engine} still repeats an older version of it.`;
  if (v === "wrong") return `${engine} contradicts it.`;
  return "Not compared yet.";
}

function speakerName(speaker: string | null) {
  const s = (speaker ?? "").toLowerCase();
  if (!s || s === "you" || s === "owner" || s === "user") return "You";
  if (s === "assistant" || s === "agent") return "Assistant";
  return speaker!;
}

function RelatedRow({ card, note, onSelect, aeo }: { card: MemoryCard; note: string | null; onSelect: (id: string) => void; aeo: boolean }) {
  return (
    <li>
      <button type="button" className="related__row" onClick={() => onSelect(card.memory_id)}>
        {aeo ? isTruthCard(card) ? <TruthShape /> : <VerdictShape verdict={card.verdict} /> : <KindDot kind={card.kind} />}
        <span className={`related__text${card.status === "superseded" ? " is-struck" : ""}`}>{card.statement}</span>
        {note ? <span className="related__note">{note}</span> : card.status !== "active" ? <StatusBadge status={card.status} /> : null}
      </button>
    </li>
  );
}

function PanelSkeleton() {
  return (
    <Loading label="Loading memory">
      <div style={{ display: "grid", gap: 14 }}>
        <Skeleton width={160} height={18} />
        <Skeleton width="92%" height={20} />
        <Skeleton width="70%" height={20} />
        <div style={{ height: 8 }} />
        {[0, 1, 2, 3].map((i) => (
          <Skeleton key={i} width={`${80 - i * 8}%`} height={12} />
        ))}
        <div style={{ height: 8 }} />
        <Skeleton height={86} radius={10} />
        <Skeleton height={86} radius={10} />
      </div>
    </Loading>
  );
}
