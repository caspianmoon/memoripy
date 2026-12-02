import { useEffect, useMemo, useState } from "react";
import type { ActionDetail, AeoAction, IngestJob, ProjectSummary } from "../types";
import { api } from "../api";
import { bumpData, useDataVersion, useLoad } from "../lib/hooks";
import { useConfig } from "../lib/config";
import { fmtAgo, fmtDate, fmtInt } from "../lib/format";
import { navigate } from "../lib/router";
import { PageHeader, ErrorNote } from "../components/PageHeader";
import { ProjectPicker } from "../components/ProjectPicker";
import { ImpactBadge, ImpactGlyph, IntervalBar, IMPACT_LABEL, pp } from "../components/Impact";
import { LineChart } from "../components/Charts";
import { useToast } from "../components/Toasts";
import { Card } from "../vendor/affectui/card-clean";
import { Badge } from "../vendor/affectui/badge-clean";
import { Button } from "../vendor/affectui/button-clean";
import { Dialog } from "../vendor/affectui/dialog-clean";
import { TextField } from "../vendor/affectui/text-field-clean";
import { SegmentedControl } from "../vendor/affectui/segmented-control-clean";
import { ThinkingLoader } from "../vendor/affectui/thinking-loader-clean";
import { EmptyState } from "../vendor/affectui/empty-state-clean";
import { Loading, Skeleton } from "../vendor/affectui/skeleton-clean";
import { IconExternal, IconMap, IconRefresh, IconSpark } from "../icons";

const KIND_LABEL: Record<AeoAction["kind"], string> = { content: "Content", source: "Source", fact: "Fact", task: "Task", publish: "Published page" };
const STATUS_TONE: Record<AeoAction["status"], "info" | "warning" | "success" | "neutral"> = { open: "info", planned: "warning", done: "success", declined: "neutral" };
const STATUS_LABEL: Record<string, string> = { open: "Open", planned: "Planned", done: "Done", declined: "Declined", live: "Live" };

export function money(v: number, currency: string | null | undefined) {
  if (!currency) return fmtInt(v);
  try {
    return new Intl.NumberFormat("en", { style: "currency", currency, maximumFractionDigits: 0 }).format(v);
  } catch {
    return `${fmtInt(v)} ${currency}`;
  }
}

/* ---------------------------------------------------------------- refresh (owners) */

/** "Refresh progress": recomputes actions, impact and value. Owners only, because it spends model requests. */
export function RefreshProgress({ onDone }: { onDone?: () => void }) {
  const config = useConfig();
  const toast = useToast();
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<IngestJob | null>(null);
  const [starting, setStarting] = useState(false);
  useEffect(() => {
    if (!jobId) return;
    let stop = false;
    let timer = 0;
    const ctrl = new AbortController();
    const poll = async () => {
      try {
        const j = await api.ingestJob(jobId, ctrl.signal);
        if (stop) return;
        setJob(j);
        if (j.status === "running") timer = window.setTimeout(poll, 700);
        else {
          if (j.status === "done") toast("Progress refreshed.");
          else toast(j.error ?? "Refreshing failed.", "error");
          setJobId(null);
          bumpData();
          onDone?.();
        }
      } catch (e) {
        if (stop || (e as Error).name === "AbortError") return;
        toast((e as Error).message, "error");
        setJobId(null);
      }
    };
    void poll();
    return () => {
      stop = true;
      ctrl.abort();
      window.clearTimeout(timer);
    };
  }, [jobId, toast, onDone]);
  if (!config.isOwner) return null;
  const running = !!jobId;
  return (
    <div className="refresh">
      {running && (
        <ThinkingLoader
          size="sm"
          phases={["Reading new answers", "Comparing with control", "Updating value"]}
          phase={!job || job.done === 0 ? 0 : job.done < job.total ? 1 : 2}
        />
      )}
      <Button
        variant="secondary"
        icon={<IconRefresh />}
        loading={starting || running}
        onClick={async () => {
          setStarting(true);
          try {
            const { job_id } = await api.refresh();
            setJob(null);
            setJobId(job_id);
          } catch (e) {
            toast((e as Error).message, "error");
          } finally {
            setStarting(false);
          }
        }}
      >
        {running ? "Refreshing…" : "Refresh progress"}
      </Button>
    </div>
  );
}

/* ---------------------------------------------------------------- screen */

export function ActionsScreen({ params, projects }: { params: URLSearchParams; projects: ProjectSummary[] }) {
  const version = useDataVersion();
  const [campaign, setCampaign] = useState("all");
  const [status, setStatus] = useState("all");
  const [nonce, setNonce] = useState(0);
  const project = campaign === "all" ? null : campaign;
  const list = useLoad((s) => api.actions({ project, status: status === "all" ? null : status }, s), `actions:${project}:${status}:${version}:${nonce}`);
  const items = list.data?.items ?? [];
  const selectedId = params.get("action") ?? items[0]?.id ?? null;
  const selected = items.find((a) => a.id === selectedId) ?? null;
  const counts = useMemo(() => {
    const live = items.filter((a) => a.live_at).length;
    const up = items.filter((a) => a.engines.some((e) => e.verdict === "up")).length;
    return { live, up };
  }, [items]);

  return (
    <div className="page page--actions">
      <PageHeader
        title="Actions"
        description={
          list.data ? (
            <>
              Every change made for AI engines, and what moved after it. {fmtInt(counts.live)} live, {fmtInt(counts.up)} with an engine that moved up.{" "}
              <span className="muted">{list.data.method.note}</span>
            </>
          ) : (
            "Every change made for AI engines, and what moved after it."
          )
        }
        actions={<RefreshProgress onDone={() => setNonce((n) => n + 1)} />}
      />
      <div className="toolbar">
        <ProjectPicker projects={projects} value={campaign} onChange={setCampaign} allLabel="All campaigns" ariaLabel="Campaign" />
        <SegmentedControl
          aria-label="Status"
          size="sm"
          value={status}
          onChange={setStatus}
          options={[
            { value: "all", label: "All" },
            { value: "open", label: "Open" },
            { value: "planned", label: "Planned" },
            { value: "done", label: "Done" },
            { value: "declined", label: "Declined" },
          ]}
        />
      </div>

      {list.error && !list.data ? (
        <ErrorNote error={list.error} onRetry={list.reload} />
      ) : !list.data ? (
        <Loading label="Loading actions" className="actions">
          <div className="actions__list">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} height={110} radius={12} />
            ))}
          </div>
          <Skeleton height={520} radius={12} />
        </Loading>
      ) : items.length === 0 ? (
        <EmptyState
          icon={<IconSpark />}
          title="No actions here yet"
          text="When you act on an opportunity, finish a task or publish a change, it shows up here with what each engine did after it."
        />
      ) : (
        <div className="actions">
          <ul className="actions__list" aria-label="Actions">
            {items.map((a) => (
              <Card key={a.id} as="li" interactive selected={a.id === selected?.id} className="action-card">
                <div className="action-card__top">
                  <Badge>{KIND_LABEL[a.kind]}</Badge>
                  <Badge tone={STATUS_TONE[a.status]}>{STATUS_LABEL[a.status]}</Badge>
                  <span className="muted action-card__live">{a.live_at ? `Live ${fmtAgo(a.live_at)}` : "Not live yet"}</span>
                </div>
                <p className="action-card__title">
                  <button
                    type="button"
                    aria-pressed={a.id === selected?.id}
                    onClick={() => navigate("actions", { action: a.id }, true)}
                  >
                    {a.title}
                  </button>
                </p>
                {a.engines.length > 0 && (
                  <div className="action-card__engines">
                    {a.engines.map((e) => (
                      <ImpactBadge key={e.engine} e={e} />
                    ))}
                  </div>
                )}
              </Card>
            ))}
          </ul>
          {selected && <ActionView key={selected.id} summary={selected} onChanged={() => setNonce((n) => n + 1)} />}
        </div>
      )}
    </div>
  );
}

/* ---------------------------------------------------------------- detail */

function ActionView({ summary, onChanged }: { summary: AeoAction; onChanged: () => void }) {
  const config = useConfig();
  const version = useDataVersion();
  const detail = useLoad((s) => api.action(summary.id, s), `action:${summary.id}:${version}`);
  const a = detail.data?.action ?? summary;
  const enginesWithData = useMemo(() => {
    const set = new Set((detail.data?.weekly ?? []).map((w) => w.engine));
    return a.engines.filter((e) => set.has(e.engine));
  }, [detail.data, a.engines]);
  const [engine, setEngine] = useState<string | null>(null);
  const chartEngine = engine ?? enginesWithData.find((e) => e.verdict === "up")?.engine ?? enginesWithData[0]?.engine ?? null;
  const history = [...a.history, ...(a.live_at && !a.history.some((h) => h.status === "live") ? [{ status: "live", at: a.live_at }] : [])].sort((x, y) =>
    x.at.localeCompare(y.at),
  );

  return (
    <section className="action" aria-labelledby="action-h">
      <header className="action__head">
        <div className="action__chips">
          <Badge>{KIND_LABEL[a.kind]}</Badge>
          <Badge tone={STATUS_TONE[a.status]}>{STATUS_LABEL[a.status]}</Badge>
          <span className="muted">from {a.origin === "opportunity" ? "an opportunity" : a.origin === "task" ? "a task" : a.origin === "campaign" ? "a campaign" : "a publish"}</span>
          {a.topic && <span className="muted">· {a.topic}</span>}
        </div>
        <h2 id="action-h" className="action__title">
          {a.title}
        </h2>
        <p className="action__live">
          {a.live_at ? (
            <>
              Live since {fmtDate(a.live_at)}
              {a.live_url && (
                <>
                  {" · "}
                  <a href={a.live_url} target="_blank" rel="noopener noreferrer" className="message__url">
                    {a.live_url.replace(/^https?:\/\//, "")} <IconExternal size={12} />
                  </a>
                </>
              )}
            </>
          ) : (
            <>Not live yet{a.target_url ? ` · target ${a.target_url.replace(/^https?:\/\//, "")}` : ""}</>
          )}
        </p>
        <div className="action__buttons">
          {config.canEdit && a.status !== "declined" && <MarkLive action={a} onDone={onChanged} />}
          {a.campaign_id && (
            <Button variant="secondary" size="sm" icon={<IconMap />} onClick={() => navigate("map", { project: a.campaign_id })}>
              On the map
            </Button>
          )}
        </div>
      </header>

      <ol className="steps" aria-label="Status history">
        {history.map((h, i) => (
          <li key={`${h.status}-${i}`} className={`steps__item steps__item--${h.status}`}>
            <span className="steps__dot" aria-hidden="true" />
            <span className="steps__label">{STATUS_LABEL[h.status] ?? h.status}</span>
            <time dateTime={h.at}>{fmtDate(h.at, { day: "numeric", month: "short" })}</time>
          </li>
        ))}
      </ol>

      <h3 className="campaign__h">What each engine did</h3>
      {a.engines.length === 0 ? (
        <p className="muted">Nothing to read yet. Each engine is compared with control prompts once the change is live and its lag window has passed.</p>
      ) : (
        <div className="impact-wrap">
          <table className="impact">
            <thead>
              <tr>
                <th scope="col">Engine</th>
                <th scope="col">Result</th>
                <th scope="col">
                  <span className="sr-only">Change against control with its interval</span>
                  <span aria-hidden="true" className="impact__axis-head">
                    <span>−25</span>
                    <span>0</span>
                    <span>+25pp</span>
                  </span>
                </th>
                <th scope="col" className="num">
                  Mentioned
                </th>
                <th scope="col" className="num">
                  Cites the page
                </th>
              </tr>
            </thead>
            <tbody>
              {a.engines.map((e) => (
                <tr key={e.engine}>
                  <th scope="row">{e.engine_label}</th>
                  <td>
                    <ImpactBadge e={e} withEngine={false} />
                  </td>
                  <td className="impact__interval" title={e.delta?.method ? `Measured by ${e.delta.method}` : undefined}>
                    <IntervalBar delta={e.delta} />
                    {e.delta && (
                      <span className="impact__range">
                        {pp(e.delta.low)} to {pp(e.delta.high)}
                      </span>
                    )}
                  </td>
                  <td className="num impact__rates">
                    {e.before != null && e.after != null ? `${e.before}% → ${e.after}%` : e.before != null ? `${e.before}% → …` : "—"}
                    <span className="impact__control">
                      control {e.control_before != null ? `${e.control_before}% → ${e.control_after != null ? `${e.control_after}%` : "…"}` : "—"}
                    </span>
                  </td>
                  <td className="num">{e.cited_url ? `${e.cited_url.before} → ${e.cited_url.after}` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="impact__note muted">
            Mentioned: share of answers to the target prompts that mention the brand, before and after. Control: the same for prompts the change shouldn't
            affect. Result = target change minus control change, with its 95% range; “so far” means the engine's reading window hasn't ended. n ={" "}
            {a.engines.map((e) => `${e.engine_label} ${e.answers.target}/${e.answers.control}`).join(", ")} answers.
          </p>
        </div>
      )}

      {detail.error && !detail.data ? (
        <ErrorNote error={detail.error} onRetry={detail.reload} />
      ) : !detail.data ? (
        <Loading label="Loading the weekly numbers">
          <Skeleton height={240} radius={10} />
        </Loading>
      ) : (
        <>
          {chartEngine && (
            <>
              <div className="action__chart-head">
                <h3 className="campaign__h">Week by week</h3>
                <SegmentedControl
                  aria-label="Engine"
                  size="sm"
                  value={chartEngine}
                  onChange={setEngine}
                  options={enginesWithData.map((e) => ({ value: e.engine, label: e.engine_label }))}
                />
              </div>
              <WeeklyChart detail={detail.data} engine={chartEngine} liveAt={a.live_at} />
            </>
          )}
          {a.value && (
            <>
              <h3 className="campaign__h">
                On the live page <span className="muted">· tracked AI visits, a floor</span>
              </h3>
              <dl className="before-after">
                <BeforeAfter label="AI visits" before={a.value.visits.before} after={a.value.visits.after} />
                <BeforeAfter label="Conversions" before={a.value.conversions.before} after={a.value.conversions.after} />
                <BeforeAfter
                  label="Revenue"
                  before={a.value.revenue.before}
                  after={a.value.revenue.after}
                  format={(v) => money(v, a.value!.revenue.currency)}
                />
              </dl>
            </>
          )}
          <div className="prompt-cols">
            <div>
              <h3 className="campaign__h">
                Target prompts <span className="muted">{detail.data.target_prompts.length}</span>
              </h3>
              <ul className="prompts">
                {detail.data.target_prompts.map((p) => (
                  <li key={p.id}>{p.text}</li>
                ))}
              </ul>
            </div>
            <div>
              <h3 className="campaign__h">
                Control prompts <span className="muted">{detail.data.control_prompts.length}</span>
              </h3>
              <ul className="prompts">
                {detail.data.control_prompts.map((p) => (
                  <li key={p.id}>{p.text}</li>
                ))}
              </ul>
            </div>
          </div>
          {detail.data.evidence.length > 0 && (
            <>
              <h3 className="campaign__h">From the answers</h3>
              <ul className="quotes">
                {detail.data.evidence.map((ev, i) => (
                  <li key={i} className="quote">
                    <blockquote className="quote__text">{ev.excerpt}</blockquote>
                    <div className="quote__meta">
                      <span className="quote__who">{a.engines.find((e) => e.engine === ev.engine)?.engine_label ?? ev.engine}</span>
                      <time dateTime={ev.captured_at}>{fmtDate(ev.captured_at)}</time>
                    </div>
                  </li>
                ))}
              </ul>
            </>
          )}
        </>
      )}
    </section>
  );
}

function BeforeAfter({ label, before, after, format = fmtInt }: { label: string; before: number; after: number; format?: (v: number) => string }) {
  const change = before > 0 ? Math.round(((after - before) / before) * 100) : null;
  return (
    <div>
      <dt>{label}</dt>
      <dd>
        <span className="muted">{format(before)}</span> → <strong>{format(after)}</strong>
        {change != null && <span className="before-after__change">{change >= 0 ? `+${change}%` : `${change}%`}</span>}
      </dd>
    </div>
  );
}

function WeeklyChart({ detail, engine, liveAt }: { detail: ActionDetail; engine: string; liveAt: string | null }) {
  const rows = detail.weekly.filter((w) => w.engine === engine).sort((x, y) => x.week.localeCompare(y.week));
  const e = detail.action.engines.find((x) => x.engine === engine);
  const liveIndex = liveAt ? rows.findIndex((r) => r.week >= liveAt.slice(0, 10)) : -1;
  return (
    <figure className="action__chart">
      <LineChart
        ariaLabel={`${e?.engine_label ?? engine}: weekly mention rate for target and control prompts`}
        labels={rows.map((r) => r.week)}
        unit="%"
        max={100}
        series={[
          { key: "target", label: "Target", color: "var(--series-1)", values: rows.map((r) => r.target) },
          { key: "control", label: "Control", color: "var(--series-control)", dashed: true, values: rows.map((r) => r.control) },
        ]}
        marker={liveIndex >= 0 ? { index: liveIndex, label: "Live" } : null}
        readout={(i) => (
          <>
            <p>
              <span className="chart__swatch" style={{ background: "var(--series-1)" }} /> Target: {rows[i].target ?? "—"}% <span className="muted">(n={rows[i].n_target})</span>
            </p>
            <p>
              <span className="chart__swatch chart__swatch--dashed" /> Control: {rows[i].control ?? "—"}% <span className="muted">(n={rows[i].n_control})</span>
            </p>
          </>
        )}
      />
      <figcaption className="muted">
        {e ? (
          <>
            <ImpactGlyph verdict={e.verdict} /> {e.engine_label}: {IMPACT_LABEL[e.verdict].toLowerCase()}
            {e.delta ? ` (${pp(e.delta.value)}, 95% range ${pp(e.delta.low)} to ${pp(e.delta.high)})` : ""}
            {e.window_complete === false && e.verdict !== "too_early" ? `, so far${e.read_until ? ` (window ends ${fmtDate(e.read_until)})` : ""}` : ""}
            {e.verdict === "too_early" && e.read_after ? `, read from ${fmtDate(e.read_after)}` : ""}.
          </>
        ) : null}
      </figcaption>
    </figure>
  );
}

function MarkLive({ action, onDone }: { action: AeoAction; onDone: () => void }) {
  const toast = useToast();
  const [open, setOpen] = useState(false);
  const [url, setUrl] = useState(action.live_url ?? action.target_url ?? "");
  const [date, setDate] = useState((action.live_at ?? new Date().toISOString()).slice(0, 10));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const save = async () => {
    if (!url.trim()) return setError("Add the page that changed.");
    setSaving(true);
    setError(null);
    try {
      await api.markLive(action.id, { url: url.trim(), date });
      toast("Marked as live. Each engine is read once its lag window passes.");
      setOpen(false);
      bumpData();
      onDone();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  };
  return (
    <Dialog
      open={open}
      onOpenChange={setOpen}
      trigger={
        <Button variant="secondary" size="sm">
          {action.live_at ? "Change live date" : "Mark as live"}
        </Button>
      }
      title={action.live_at ? "Change when it went live" : "Mark as live"}
      description="The day the change went live starts each engine's lag window. Measurements compare the weeks before and after it."
      footer={
        <>
          {error && (
            <span className="editor__error" role="alert">
              {error}
            </span>
          )}
          <Button variant="secondary" onClick={() => setOpen(false)}>
            Cancel
          </Button>
          <Button loading={saving} onClick={save}>
            Save
          </Button>
        </>
      }
    >
      <form
        className="editor"
        onSubmit={(e) => {
          e.preventDefault();
          void save();
        }}
      >
        <TextField label="Live page" placeholder="https://acme.example/pricing" value={url} onChange={(e) => setUrl(e.target.value)} data-autofocus />
        <TextField label="Went live on" type="date" value={date} onChange={(e) => setDate(e.target.value)} />
      </form>
    </Dialog>
  );
}
