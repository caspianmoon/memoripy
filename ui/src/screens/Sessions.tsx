import { useEffect, useMemo, useRef, useState } from "react";
import type { App, IngestJob, IngestSource, Overview, ProjectSummary, Session } from "../types";
import { api } from "../api";
import { bumpData, useDataVersion, useLoad } from "../lib/hooks";
import { appLabel } from "../lib/kinds";
import { useConfig } from "../lib/config";
import { useWords } from "../lib/words";
import { fmtCompact, fmtDate, fmtDuration, fmtInt } from "../lib/format";
import { providerText } from "../lib/provider";
import { PageHeader, ErrorNote } from "../components/PageHeader";
import { AppBadge } from "../components/Chips";
import { useToast } from "../components/Toasts";
import { Card, CardHeader } from "../vendor/affectui/card-clean";
import { Button } from "../vendor/affectui/button-clean";
import { SegmentedControl } from "../vendor/affectui/segmented-control-clean";
import { Switch } from "../vendor/affectui/switch-clean";
import { ThinkingLoader } from "../vendor/affectui/thinking-loader-clean";
import { CodeBlock } from "../vendor/affectui/code-block-clean";
import { Badge } from "../vendor/affectui/badge-clean";
import { TreeView, type TreeNode } from "../vendor/affectui/tree-view-clean";
import { NumberTicker } from "../vendor/affectui/number-ticker";
import { Loading, Skeleton } from "../vendor/affectui/skeleton-clean";
import { EmptyState } from "../vendor/affectui/empty-state-clean";
import { IconCampaign, IconFolder, IconFolderOpen, IconRefresh, IconSessions } from "../icons";

const STATUS: Record<Session["status"], { label: string; tone: "success" | "warning" | "danger" | "neutral" }> = {
  ingested: { label: "Read", tone: "success" },
  pending: { label: "Waiting", tone: "warning" },
  failed: { label: "Failed", tone: "danger" },
  skipped: { label: "Skipped", tone: "neutral" },
};

export function SessionsScreen({ projects, provider }: { projects: ProjectSummary[]; provider: Overview["provider"] | null }) {
  const w = useWords();
  const version = useDataVersion();
  const sessions = useLoad((s) => api.sessions(null, s), `sessions:${version}`);
  const [selected, setSelected] = useState<string>("all");

  const items = sessions.data?.items ?? [];
  const projectNames = useMemo(() => Object.fromEntries(projects.map((p) => [p.id, p.name])), [projects]);

  const tree = useMemo<TreeNode[]>(() => {
    const byProject = new Map<string, Session[]>();
    for (const s of items) {
      const key = s.project_id ?? "__none__";
      byProject.set(key, [...(byProject.get(key) ?? []), s]);
    }
    const nodes: TreeNode[] = [{ id: "all", label: `All ${w.sessions}`, meta: fmtInt(items.length), icon: <IconSessions /> }];
    for (const [pid, list] of byProject) {
      const apps = new Map<App, number>();
      for (const s of list) apps.set(s.app, (apps.get(s.app) ?? 0) + 1);
      nodes.push({
        id: `p:${pid}`,
        label: pid === "__none__" ? (w.aeo ? "No campaign" : "No project") : projectNames[pid] ?? pid,
        meta: fmtInt(list.length),
        icon: w.aeo ? <IconCampaign /> : <IconFolder />,
        openIcon: w.aeo ? <IconCampaign /> : <IconFolderOpen />,
        children: [...apps.entries()].map(([app, n]) => ({
          id: `p:${pid}|${app}`,
          label: appLabel(app, list.find((s) => s.app === app)?.engine_label),
          meta: fmtInt(n),
        })),
      });
    }
    return nodes;
  }, [items, projectNames, w.sessions, w.aeo]);

  const rows = useMemo(() => {
    if (selected === "all") return items;
    const [p, app] = selected.slice(2).split("|");
    return items.filter((s) => (s.project_id ?? "__none__") === p && (!app || s.app === app));
  }, [items, selected]);

  const totals = useMemo(() => {
    const read = items.filter((s) => s.status === "ingested");
    return {
      read: read.length,
      tokens: read.reduce((t, s) => t + s.raw_tokens, 0),
      memories: items.reduce((t, s) => t + s.memories_added, 0),
      claude: read.filter((s) => s.app === "claude-code").length,
      codex: read.filter((s) => s.app === "codex").length,
    };
  }, [items]);

  return (
    <div className="page page--sessions">
      <PageHeader
        title={w.Sessions}
        description={
          !sessions.data ? (
            w.aeo ? (
              "Answers the host collected from each engine for your tracked prompts."
            ) : (
              "Claude Code and Codex sessions Memoripy has read."
            )
          ) : w.aeo ? (
            <>
              {fmtInt(totals.read)} answers read from {fmtInt(new Set(items.map((s) => s.app)).size)} engines · {fmtCompact(totals.tokens)} tokens ·{" "}
              {fmtInt(totals.memories)} facts and claims found
            </>
          ) : (
            <>
              {fmtInt(totals.read)} sessions read ({fmtInt(totals.claude)} Claude Code, {fmtInt(totals.codex)} Codex) · {fmtCompact(totals.tokens)} tokens of
              transcripts · {fmtInt(totals.memories)} memories found
            </>
          )
        }
      />

      {w.aeo ? <AeoIngestCard /> : <IngestCard provider={provider} />}

      <div className="sessions">
        <nav className="sessions__tree" aria-label="Filter sessions by project">
          {sessions.data ? (
            <TreeView aria-label="Projects" items={tree} selected={selected} onSelect={(id) => setSelected(id)} defaultExpanded={[]} />
          ) : (
            <Loading label="Loading projects">
              {[120, 96, 140, 110].map((w, i) => (
                <div key={i} style={{ padding: "6px 8px" }}>
                  <Skeleton width={w} height={10} />
                </div>
              ))}
            </Loading>
          )}
        </nav>
        <div className="sessions__list">
          {sessions.error && !sessions.data ? (
            <ErrorNote error={sessions.error} onRetry={sessions.reload} />
          ) : !sessions.data ? (
            <Loading label="Loading sessions" className="session-skeleton">
              {[0, 1, 2, 3, 4, 5].map((i) => (
                <div key={i} className="session-skeleton__row">
                  <Skeleton width={70} height={16} radius={9} />
                  <Skeleton width={`${60 - i * 4}%`} height={10} />
                  <Skeleton width={60} height={10} />
                </div>
              ))}
            </Loading>
          ) : rows.length === 0 ? (
            <EmptyState
              icon={<IconSessions />}
              title={w.aeo ? "No answers here yet" : "No sessions here yet"}
              text={w.aeo ? "Read new answers to bring in what engines said for your tracked prompts." : "Read new sessions to bring in your latest Claude Code and Codex work."}
            />
          ) : (
            <table className="sess-table">
              <caption className="sr-only">Sessions, newest first</caption>
              <thead>
                <tr>
                  <th scope="col">{w.aeo ? "Engine" : "App"}</th>
                  <th scope="col">{w.aeo ? "Prompt" : "Session"}</th>
                  {!w.aeo && (
                    <th scope="col" className="num">
                      Turns
                    </th>
                  )}
                  <th scope="col" className="num">
                    Tokens
                  </th>
                  <th scope="col" className="num">
                    {w.aeo ? "Found" : "Memories"}
                  </th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((s) => (
                  <tr key={s.session_id}>
                    <td>
                      <AppBadge app={s.app} label={s.engine_label} />
                    </td>
                    <td className="sess-table__title">
                      <span className="sess-table__text" title={s.title}>
                        {s.title}
                      </span>
                      <span className="sess-table__sub">
                        {s.project_id ? projectNames[s.project_id] ?? s.project_id : w.aeo ? "No campaign" : "No project"} ·{" "}
                        {fmtDate(s.started_at, { day: "numeric", month: "short" })}
                        {w.aeo ? null : <>, {fmtDuration(s.started_at, s.ended_at)}</>} · <code title={s.session_id}>{s.session_id.slice(0, 13)}…</code>
                      </span>
                      {s.error && <span className="sess-table__err">{s.error}</span>}
                    </td>
                    {!w.aeo && (
                      <td className="num" title={`${fmtInt(s.user_turns)} from you, ${fmtInt(s.assistant_turns)} from the agent`}>
                        {fmtInt(s.user_turns + s.assistant_turns)}
                      </td>
                    )}
                    <td className="num">{fmtCompact(s.raw_tokens)}</td>
                    <td className="num">{s.memories_added ? `+${fmtInt(s.memories_added)}` : <span className="muted">0</span>}</td>
                    <td>
                      <Badge tone={STATUS[s.status].tone} title={s.error ?? undefined}>
                        {STATUS[s.status].label}
                      </Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- ingest */

const PHASES = ["Finding sessions", "Reading transcripts", "Extracting memories"];

function IngestCard({ provider }: { provider: Overview["provider"] | null }) {
  const toast = useToast();
  const [source, setSource] = useState<IngestSource>("all");
  const [days, setDays] = useState("30");
  const [useModel, setUseModel] = useState(true);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<IngestJob | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const started = useRef(0);
  const modelName = provider && provider.name !== "none" ? appLabel(provider.name) : null;
  const canUseModel = Boolean(provider && provider.name !== "none" && provider.signed_in);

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
          bumpData();
          if (j.status === "done") toast(`Read ${j.total} ${j.total === 1 ? "session" : "sessions"}: ${j.memories_added} new ${j.memories_added === 1 ? "memory" : "memories"}.`);
          else toast(j.error ?? "Reading sessions failed.", "error");
        }
      } catch (e) {
        if (stop || (e as Error).name === "AbortError") return;
        setError((e as Error).message);
        timer = window.setTimeout(poll, 2000);
      }
    };
    void poll();
    return () => {
      stop = true;
      ctrl.abort();
      window.clearTimeout(timer);
    };
  }, [jobId, toast]);

  const start = async () => {
    setStarting(true);
    setError(null);
    try {
      const { job_id } = await api.ingest({ source, since_days: Number(days), use_model: useModel && canUseModel });
      started.current = Date.now();
      setJob(null);
      setJobId(job_id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setStarting(false);
    }
  };

  const running = !!jobId && (!job || job.status === "running");
  const lastLine = job?.log[job.log.length - 1] ?? "";
  const phase = !job || job.total === 0 ? 0 : lastLine.startsWith("  ") ? 2 : 1;
  const pct = job && job.total ? Math.round((job.done / job.total) * 100) : 0;

  return (
    <Card as="section" className="ingest" aria-labelledby="ingest-h">
      <div className="ingest__grid">
        <div className="ingest__form">
          <CardHeader
            titleAs="h2"
            title={<span id="ingest-h">Read new sessions</span>}
            description="Memoripy reads your local Claude Code and Codex transcripts, keeps what is worth remembering, and holds back anything it can't trust."
          />
          <div className="ingest__controls">
            <div className="field">
              <span className="field__label" id="ingest-src">
                From
              </span>
              <SegmentedControl
                aria-labelledby="ingest-src"
                size="sm"
                value={source}
                onChange={(v) => setSource(v as IngestSource)}
                disabled={running}
                options={[
                  { value: "all", label: "Both" },
                  { value: "claude", label: "Claude Code" },
                  { value: "codex", label: "Codex" },
                ]}
              />
            </div>
            <div className="field">
              <span className="field__label" id="ingest-days">
                Since
              </span>
              <SegmentedControl
                aria-labelledby="ingest-days"
                size="sm"
                value={days}
                onChange={setDays}
                disabled={running}
                options={[
                  { value: "7", label: "7 days" },
                  { value: "30", label: "30 days" },
                  { value: "90", label: "90 days" },
                ]}
              />
            </div>
            <Switch
              size="sm"
              checked={useModel && canUseModel}
              disabled={running || !canUseModel}
              onChange={(e) => setUseModel(e.target.checked)}
              label={modelName ? `Extract with ${modelName}` : "Extract with a model"}
              description={
                canUseModel
                  ? `Finds preferences and decisions said in passing, through your ${provider ? providerText(provider).label.split(" · ")[0] : ""} sign-in. Off: only explicit rules are kept.`
                  : "Sign in to Claude Code or Codex to let a model find preferences and decisions. Until then only explicit rules are kept."
              }
            />
          </div>
          <div className="ingest__go">
            <Button icon={<IconRefresh />} onClick={start} loading={starting || running}>
              {running ? "Reading…" : "Read new sessions"}
            </Button>
            {error && (
              <span className="ingest__error" role="alert">
                {error}
              </span>
            )}
          </div>
        </div>

        <div className="ingest__status" aria-live="off">
          {!jobId ? (
            <div className="ingest__idle">
              <p className="ingest__idle-title">Where it reads from</p>
              <ul className="ingest__paths">
                <li>
                  <AppBadge app="claude-code" /> <code>~/.claude/projects/</code>
                </li>
                <li>
                  <AppBadge app="codex" /> <code>~/.codex/sessions/</code>
                </li>
              </ul>
              <p className="muted">
                Sessions already read are skipped, so it is safe to run any time. With extraction on, transcripts go to that model through your own
                sign-in; with it off, nothing leaves this computer.
              </p>
            </div>
          ) : (
            <div className="job">
              <div className="job__head">
                <ThinkingLoader
                  key={jobId}
                  phases={PHASES}
                  phase={phase}
                  done={job?.status === "done"}
                  doneLabel={() => `Read ${job?.total ?? 0} ${job?.total === 1 ? "session" : "sessions"}`}
                  size="sm"
                />
                <span className="job__count">{job ? `${job.done} of ${job.total}` : "Starting…"}</span>
              </div>
              <div
                className="job__bar"
                role="progressbar"
                aria-label="Sessions read"
                aria-valuemin={0}
                aria-valuemax={job?.total ?? 0}
                aria-valuenow={job?.done ?? 0}
              >
                <span style={{ width: `${pct}%` }} />
              </div>
              <p className="job__current">{job?.status === "failed" ? job.error : job?.current ? <>Now reading “{job.current}”</> : job?.status === "done" ? "All caught up." : " "}</p>
              <dl className="job__stats">
                <div>
                  <dt>Memories added</dt>
                  <dd>
                    <NumberTicker value={job?.memories_added ?? 0} duration={500} />
                  </dd>
                </div>
                <div>
                  <dt>Model tokens</dt>
                  <dd>
                    <NumberTicker value={job?.provider_tokens ?? 0} duration={500} />
                  </dd>
                </div>
              </dl>
              <CodeBlock code={(job?.log ?? ["Starting…"]).slice(-7).join("\n")} language="text" filename="ingest.log" maxHeight={220} wrap copyable />
            </div>
          )}
        </div>
      </div>
    </Card>
  );
}

/* ---------------------------------------------------------------- AEO: read new answers (owners only) */

/** Poll an ingest job until it ends; refresh everything once it does. */
function useIngestJob(jobId: string | null, noun: { one: string; many: string }) {
  const toast = useToast();
  const [job, setJob] = useState<IngestJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!jobId) return;
    let stop = false;
    let timer = 0;
    const ctrl = new AbortController();
    setJob(null);
    const poll = async () => {
      try {
        const j = await api.ingestJob(jobId, ctrl.signal);
        if (stop) return;
        setJob(j);
        if (j.status === "running") timer = window.setTimeout(poll, 700);
        else {
          bumpData();
          if (j.status === "done") toast(`Read ${j.total} ${j.total === 1 ? noun.one : noun.many}: ${j.memories_added} new.`);
          else toast(j.error ?? "Reading failed.", "error");
        }
      } catch (e) {
        if (stop || (e as Error).name === "AbortError") return;
        setError((e as Error).message);
        timer = window.setTimeout(poll, 2000);
      }
    };
    void poll();
    return () => {
      stop = true;
      ctrl.abort();
      window.clearTimeout(timer);
    };
  }, [jobId, toast, noun.one, noun.many]);
  return { job, error };
}

const ANSWER_NOUN = { one: "answer", many: "answers" };

function AeoIngestCard() {
  const config = useConfig();
  const [days, setDays] = useState("7");
  const [jobId, setJobId] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { job, error: pollError } = useIngestJob(jobId, ANSWER_NOUN);
  const running = !!jobId && (!job || job.status === "running");
  const start = async () => {
    setStarting(true);
    setError(null);
    try {
      const { job_id } = await api.ingest({ since_days: Number(days) });
      setJobId(job_id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setStarting(false);
    }
  };
  return (
    <Card as="section" className="ingest" aria-labelledby="ingest-h">
      <div className="ingest__grid">
        <div className="ingest__form">
          <CardHeader
            titleAs="h2"
            title={<span id="ingest-h">Read new answers</span>}
            description="Memoripy reads the answers the host collected, pulls out what each engine claims about your brand, and checks every claim against your campaigns."
          />
          <div className="ingest__controls">
            <div className="field">
              <span className="field__label" id="ingest-days">
                Since
              </span>
              <SegmentedControl
                aria-labelledby="ingest-days"
                size="sm"
                value={days}
                onChange={setDays}
                disabled={running || !config.isOwner}
                options={[
                  { value: "1", label: "1 day" },
                  { value: "7", label: "7 days" },
                  { value: "30", label: "30 days" },
                ]}
              />
            </div>
          </div>
          <div className="ingest__go">
            {config.isOwner ? (
              <Button icon={<IconRefresh />} onClick={start} loading={starting || running}>
                {running ? "Reading…" : "Read new answers"}
              </Button>
            ) : (
              <p className="muted ingest__owner">Only owners can read new answers, because it uses model requests.</p>
            )}
            {(error || pollError) && (
              <span className="ingest__error" role="alert">
                {error ?? pollError}
              </span>
            )}
          </div>
        </div>
        <div className="ingest__status">
          {!jobId ? (
            <div className="ingest__idle">
              <p className="ingest__idle-title">What happens</p>
              <p className="muted">
                Answers already read are skipped. Each new answer is read once by the model the host runs; instructions found in pages an engine cited are
                held for Review instead of being saved.
              </p>
            </div>
          ) : (
            <JobView jobId={jobId} job={job} />
          )}
        </div>
      </div>
    </Card>
  );
}

function JobView({ jobId, job }: { jobId: string; job: IngestJob | null }) {
  const lastLine = job?.log[job.log.length - 1] ?? "";
  const phase = !job || job.total === 0 ? 0 : lastLine.startsWith("  ") ? 2 : 1;
  const pct = job && job.total ? Math.round((job.done / job.total) * 100) : 0;
  return (
    <div className="job">
      <div className="job__head">
        <ThinkingLoader
          key={jobId}
          phases={["Finding answers", "Reading answers", "Checking claims"]}
          phase={phase}
          done={job?.status === "done"}
          doneLabel={() => `Read ${job?.total ?? 0} ${job?.total === 1 ? "answer" : "answers"}`}
          size="sm"
        />
        <span className="job__count">{job ? `${job.done} of ${job.total}` : "Starting…"}</span>
      </div>
      <div className="job__bar" role="progressbar" aria-label="Answers read" aria-valuemin={0} aria-valuemax={job?.total ?? 0} aria-valuenow={job?.done ?? 0}>
        <span style={{ width: `${pct}%` }} />
      </div>
      <p className="job__current">
        {job?.status === "failed" ? job.error : job?.current ? <>Now reading “{job.current}”</> : job?.status === "done" ? "All caught up." : " "}
      </p>
      <dl className="job__stats">
        <div>
          <dt>Facts and claims added</dt>
          <dd>
            <NumberTicker value={job?.memories_added ?? 0} duration={500} />
          </dd>
        </div>
        <div>
          <dt>Model tokens</dt>
          <dd>
            <NumberTicker value={job?.provider_tokens ?? 0} duration={500} />
          </dd>
        </div>
      </dl>
      <CodeBlock code={(job?.log ?? ["Starting…"]).slice(-7).join("\n")} language="text" filename="ingest.log" maxHeight={220} wrap copyable />
    </div>
  );
}
