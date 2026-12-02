import { useMemo, useState, type ReactNode } from "react";
import type { ChangeType, Kind, Overview, RecentChange, Verdict } from "../types";
import type { Loadable } from "../lib/hooks";
import { KINDS, KIND_HINT, KIND_LABEL, kindVar } from "../lib/kinds";
import { fmtAgo, fmtCompact, fmtInt } from "../lib/format";
import { navigate } from "../lib/router";
import { useConfig } from "../lib/config";
import { useWords } from "../lib/words";
import { useLoad } from "../lib/hooks";
import { api } from "../api";
import { Link } from "../components/Link";
import { VERDICT_LABEL, appLabel, isClaimCard, verdictVar } from "../lib/kinds";
import { Card, CardContent, CardHeader } from "../vendor/affectui/card-clean";
import { NumberTicker } from "../vendor/affectui/number-ticker";
import { TextReveal } from "../vendor/affectui/text-reveal";
import { ChangeSummary, type MetricChange } from "../vendor/affectui/change-summary-clean";
import { CodeBlock } from "../vendor/affectui/code-block-clean";
import { Badge } from "../vendor/affectui/badge-clean";
import { Button } from "../vendor/affectui/button-clean";
import { NotificationStack, type Notice } from "../vendor/affectui/notification-stack-clean";
import { Loading, Skeleton } from "../vendor/affectui/skeleton-clean";
import { EmptyState } from "../vendor/affectui/empty-state-clean";
import { AppBadge, ProjectTag, VerdictShape } from "../components/Chips";
import { ImpactBadge } from "../components/Impact";
import { ErrorNote } from "../components/PageHeader";
import { providerText } from "../lib/provider";
import {
  IconArrowRight,
  IconCampaign,
  IconDatabase,
  IconFolder,
  IconHistory,
  IconMap,
  IconPencil,
  IconPlus,
  IconRecall,
  IconReview,
  IconSessions,
  IconTrash,
} from "../icons";

const CHANGE_META: Record<ChangeType, { label: string; icon: ReactNode }> = {
  added: { label: "Learned", icon: <IconPlus /> },
  superseded: { label: "Replaced", icon: <IconHistory /> },
  corrected: { label: "Corrected", icon: <IconPencil /> },
  forgotten: { label: "Forgotten", icon: <IconTrash /> },
  quarantined: { label: "Held back", icon: <IconReview /> },
};

export function OverviewScreen({ overview }: { overview: Loadable<Overview> }) {
  const { data, error, reload } = overview;
  if (error && !data)
    return (
      <div className="page">
        <ErrorNote error={error} onRetry={reload} />
      </div>
    );
  if (!data) return <OverviewSkeleton />;
  return <OverviewBody data={data} />;
}

function OverviewBody({ data }: { data: Overview }) {
  const w = useWords();
  if (w.aeo) return <AeoOverview data={data} />;
  return <AgentOverview data={data} />;
}

function AgentOverview({ data }: { data: Overview }) {
  const { counts, tokens } = data;
  const projectNames = useMemo(() => Object.fromEntries(data.projects.map((p) => [p.id, p.name])), [data.projects]);
  const empty = counts.memories === 0 && counts.sessions === 0;
  const avgRaw = tokens.saved_percent < 100 ? tokens.average_pack_tokens / Math.max(0.0001, 1 - tokens.saved_percent / 100) : 0;

  return (
    <div className="page page--overview">
      <header className="hero">
        <div className="hero__text">
          <p className="hero__eyebrow">Shared by Claude Code and Codex</p>
          <TextReveal as="h1" className="hero__title" text="One memory for every agent you work with." stagger={45} />
          <p className="hero__desc">
            {empty ? (
              <>Nothing remembered yet. Read your Claude Code and Codex sessions, and what your agents learned shows up here, each memory with the exact words it came from.</>
            ) : (
              <>
                {fmtInt(counts.active)} things your agents know, learned from {fmtInt(counts.sessions)} sessions across {fmtInt(counts.projects)}{" "}
                {counts.projects === 1 ? "project" : "projects"}. Every memory keeps the exact words it came from.
              </>
            )}
          </p>
        </div>
        <div className="hero__actions">
          {empty ? (
            <Button icon={<IconSessions />} onClick={() => navigate("sessions")}>
              Read your sessions
            </Button>
          ) : (
            <>
              <Button variant="secondary" icon={<IconRecall />} onClick={() => navigate("recall")}>
                Ask your memory
              </Button>
              <Button icon={<IconMap />} onClick={() => navigate("map")}>
                Open the map
              </Button>
            </>
          )}
        </div>
      </header>

      <section className="stats" aria-label="Totals">
        <Stat
          label="Memories"
          value={counts.memories}
          sub={
            <>
              {fmtInt(counts.active)} active · {fmtInt(counts.superseded)} replaced
            </>
          }
        />
        <Stat label="Sessions read" value={counts.sessions} sub={<>{fmtCompact(tokens.raw_session_tokens)} tokens of transcripts</>} />
        <Stat label="Projects" value={counts.projects} sub={<>{fmtInt(counts.evidence)} evidence quotes kept</>} />
        {tokens.raw_session_tokens > 0 ? (
          <Stat
            label="Tokens saved"
            value={tokens.saved_percent}
            suffix="%"
            fraction
            sub={
              <>
                {fmtInt(tokens.average_pack_tokens)} per pack{avgRaw ? <> vs {fmtCompact(avgRaw)} raw</> : null}
              </>
            }
          />
        ) : (
          <Card className="stat">
            <p className="stat__label">Tokens saved</p>
            <p className="stat__value stat__value--none">—</p>
            <p className="stat__sub">Shown once sessions are read</p>
          </Card>
        )}
      </section>

      <div className="overview-grid">
        <RecentChanges changes={data.recent_changes} projectNames={projectNames} />
        <div className="overview-side">
          <WeekSummary changes={data.recent_changes} />
          <Notices data={data} />
        </div>
      </div>

      <div className="overview-grid overview-grid--b">
        <KindBreakdown byKind={counts.by_kind} />
        <Agents data={data} />
      </div>

      <section className="section" aria-labelledby="projects-h">
        <div className="section__head">
          <h2 id="projects-h" className="section__title">
            Projects
          </h2>
          <p className="section__desc">Memories tied to a project only reach agents working in it. Personal ones go everywhere.</p>
        </div>
        <ul className="projects">
          {data.projects.map((p) => (
            <Card key={p.id} as="li" interactive>
              <CardHeader
                icon={<IconFolder />}
                title={<Link to="map" params={{ project: p.id }}>{p.name}</Link>}
                description={<span className="mono-sm">{p.path ?? "—"}</span>}
                action={<IconArrowRight className="muted-icon" />}
              />
              <CardContent>
                <dl className="project-stats">
                  <div>
                    <dt>Memories</dt>
                    <dd>{fmtInt(p.memories)}</dd>
                  </div>
                  <div>
                    <dt>Sessions</dt>
                    <dd>{fmtInt(p.sessions)}</dd>
                  </div>
                  <div>
                    <dt>Last session</dt>
                    <dd>{fmtAgo(p.last_seen)}</dd>
                  </div>
                </dl>
              </CardContent>
            </Card>
          ))}
        </ul>
      </section>

      <footer className="store-line">
        <IconDatabase />
        <span className="mono-sm">{data.store.path}</span>
        <span>SQLite {data.store.sqlite_version}</span>
      </footer>
    </div>
  );
}

function Stat({ label, value, sub, suffix, fraction }: { label: string; value: number; sub: ReactNode; suffix?: string; fraction?: boolean }) {
  return (
    <Card className="stat">
      <p className="stat__label">{label}</p>
      <p className="stat__value">
        <NumberTicker value={value} format={fraction ? { maximumFractionDigits: 1, minimumFractionDigits: 1 } : { maximumFractionDigits: 0 }} />
        {suffix && <span className="stat__suffix">{suffix}</span>}
      </p>
      <p className="stat__sub">{sub}</p>
    </Card>
  );
}

function RecentChanges({ changes, projectNames }: { changes: RecentChange[]; projectNames: Record<string, string> }) {
  const [all, setAll] = useState(false);
  const w = useWords();
  const readLink = w.aeo ? "Read new answers" : "Read your sessions";
  const shown = all ? changes : changes.slice(0, 8);
  return (
    <Card as="section" className="feed" aria-labelledby="feed-h">
      <CardHeader
        titleAs="h2"
        title={<span id="feed-h">Recent changes</span>}
        description={w.aeo ? `What engines started saying about ${w.brand}, what changed, and what was held back.` : "What your agents learned, replaced or were stopped from saving."}
      />
      {changes.length === 0 ? (
        <p className="muted">
          Nothing yet. <Link to="sessions">{readLink}</Link> to start.
        </p>
      ) : (
        <ol className="feed__list">
          {shown.map((c, i) => {
            const meta = CHANGE_META[c.change];
            const body = (
              <>
                <span className={`feed__icon feed__icon--${c.change}`}>{meta.icon}</span>
                <span className="feed__main">
                  <span className="feed__what">{meta.label}</span>
                  <span className={`feed__statement${c.change === "superseded" || c.change === "forgotten" ? " is-struck" : ""}`}>{c.statement}</span>
                </span>
                <span className="feed__meta">
                  <ProjectTag id={c.project_id} name={c.project_id ? projectNames[c.project_id] : undefined} none={w.everywhere} />
                  <AppBadge app={c.app} />
                  <time dateTime={c.at}>{fmtAgo(c.at)}</time>
                </span>
              </>
            );
            return (
              <li key={`${c.at}-${i}`}>
                {c.memory_id ? (
                  <Link className="feed__row" to="map" params={{ memory: c.memory_id }}>
                    {body}
                  </Link>
                ) : (
                  <Link className="feed__row" to="review">
                    {body}
                  </Link>
                )}
              </li>
            );
          })}
        </ol>
      )}
      {changes.length > 8 && (
        <button type="button" className="link-btn feed__more" onClick={() => setAll((a) => !a)} aria-expanded={all}>
          {all ? "Show fewer" : `Show all ${changes.length}`}
        </button>
      )}
    </Card>
  );
}

function WeekSummary({ changes }: { changes: RecentChange[] }) {
  const aeo = useWords().aeo;
  const weekAgo = Date.now() - 7 * 86_400_000;
  const recent = changes.filter((c) => new Date(c.at).getTime() >= weekAgo);
  const n = (t: ChangeType) => recent.filter((c) => c.change === t).length;
  const rows: MetricChange[] = aeo
    ? [
        { label: "New claims", change: n("added") ? `Up ${n("added")} from new answers` : "Nothing new", tone: n("added") ? "good" : "neutral", direction: "up" },
        { label: "Changed answers", change: n("superseded") ? `${n("superseded")} ${n("superseded") === 1 ? "engine changed" : "engines changed"} what it says` : "No engine changed its answer", tone: "neutral", direction: "up" },
        { label: "Held back", change: n("quarantined") ? `${n("quarantined")} instruction${n("quarantined") === 1 ? "" : "s"} from cited pages` : "Nothing held back", tone: "neutral", direction: "up" },
      ]
    : [
    { label: "Learned", change: n("added") ? `Up ${n("added")} new memories` : "Nothing new", tone: n("added") ? "good" : "neutral", direction: "up" },
    { label: "Replaced", change: n("superseded") ? `${n("superseded")} ${n("superseded") === 1 ? "fact" : "facts"} changed, history kept` : "No facts changed", tone: "neutral", direction: "up" },
    { label: "Corrected by you", change: `${n("corrected")} ${n("corrected") === 1 ? "memory" : "memories"}`, tone: "neutral", direction: "up" },
    { label: "Held back", change: n("quarantined") ? `${n("quarantined")} unsafe or unverified` : "Nothing held back", tone: "neutral", direction: "up" },
      ];
  return <ChangeSummary title="This week" period="Last 7 days" changes={rows} />;
}

function Notices({ data }: { data: Overview }) {
  const aeo = useWords().aeo;
  const notices = useMemo<Notice[]>(() => {
    const list: Notice[] = [];
    if (data.counts.review > 0)
      list.push({
        id: "review",
        badge: "Review",
        title: `${data.counts.review} ${data.counts.review === 1 ? "item waits" : "items wait"} for you`,
        text: aeo
          ? "Instructions found in pages engines cited, and claims Memoripy couldn't check, wait here instead of being saved."
          : "Things agents asked to remember, instructions found in web pages and claims Memoripy couldn't verify wait here instead of being saved.",
        action: { label: "Open Review", onClick: () => navigate("review") },
        pattern: "grid",
      });
    (data.store?.warnings ?? []).forEach((w, i) =>
      list.push({ id: `warn-${i}`, badge: "Store", title: "Heads up", text: w, pattern: "orbit" }),
    );
    return list;
  }, [data, aeo]);
  if (!notices.length) return null;
  return <NotificationStack notices={notices} />;
}

function KindBreakdown({ byKind }: { byKind: Record<Kind, number> }) {
  const max = Math.max(1, ...KINDS.map((k) => byKind[k] ?? 0));
  const total = KINDS.reduce((t, k) => t + (byKind[k] ?? 0), 0);
  return (
    <Card as="section" aria-labelledby="kinds-h">
      <CardHeader titleAs="h2" title={<span id="kinds-h">What it knows</span>} description={`${fmtInt(total)} memories by kind`} />
      <ul className="kinds">
        {KINDS.map((k) => {
          const v = byKind[k] ?? 0;
          return (
            <li key={k} className="kinds__row" title={KIND_HINT[k]}>
              <span className="kinds__name">
                <span className="kind-dot" style={{ background: kindVar(k) }} aria-hidden="true" />
                {KIND_LABEL[k]}
              </span>
              <span className="kinds__track" aria-hidden="true">
                <span className="kinds__bar" style={{ width: `${(v / max) * 100}%`, background: kindVar(k) }} />
              </span>
              <span className="kinds__num">{fmtInt(v)}</span>
            </li>
          );
        })}
      </ul>
    </Card>
  );
}

function Agents({ data }: { data: Overview }) {
  const p = providerText(data.provider);
  const rows = [
    { key: "claude", name: "Claude Code", on: !!data.integrations?.claude_code, cmd: "memoripy setup claude", what: "Adds the memory tools and a session-start hook." },
    { key: "codex", name: "Codex", on: !!data.integrations?.codex, cmd: "memoripy setup codex", what: "Adds the memory tools to Codex's MCP config." },
  ];
  return (
    <Card as="section" aria-labelledby="agents-h">
      <CardHeader
        titleAs="h2"
        title={<span id="agents-h">Agents</span>}
        description="Who reads this memory, and who reads your sessions."
      />
      <ul className="agents">
        {rows.map((r) => (
          <li key={r.key} className="agents__row">
            <div className="agents__line">
              <span className="agents__name">{r.name}</span>
              {r.on ? (
                <Badge tone="success" dot>
                  Connected
                </Badge>
              ) : (
                <Badge tone="warning" dot>
                  Not set up
                </Badge>
              )}
            </div>
            {r.on ? (
              <p className="agents__what">Gets a context pack at the start of every session.</p>
            ) : (
              <>
                <p className="agents__what">{r.what} Run this once in a terminal:</p>
                <CodeBlock language="bash" code={r.cmd} />
              </>
            )}
          </li>
        ))}
        <li className="agents__row agents__row--provider">
          <div className="agents__line">
            <span className="agents__name">Reads sessions with</span>
            <Badge tone={p.tone} dot>
              {p.label}
            </Badge>
          </div>
          <p className="agents__what">
            {data.provider?.model ? (
              <>
                Model <code>{data.provider?.model}</code>, through your own sign-in. No API key stored.
              </>
            ) : (
              "Uses your own sign-in. No API key stored."
            )}
          </p>
        </li>
      </ul>
    </Card>
  );
}

function OverviewSkeleton() {
  return (
    <div className="page page--overview">
      <Loading label="Loading overview">
        <div className="hero">
          <div className="hero__text">
            <Skeleton width={180} height={12} />
            <div style={{ height: 14 }} />
            <Skeleton width="70%" height={30} />
            <div style={{ height: 14 }} />
            <Skeleton width="55%" height={14} />
          </div>
        </div>
        <div className="stats">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="stat stat--skeleton">
              <Skeleton width={90} height={10} />
              <Skeleton width={110} height={28} />
              <Skeleton width={140} height={10} />
            </div>
          ))}
        </div>
      </Loading>
    </div>
  );
}

/* ------------------------------------------------------------------ AEO (inside the host) */

function AeoOverview({ data }: { data: Overview }) {
  const w = useWords();
  const config = useConfig();
  const { counts, tokens } = data;
  const projectNames = useMemo(() => Object.fromEntries(data.projects.map((p) => [p.id, p.name])), [data.projects]);
  const noCampaigns = data.projects.length === 0;
  const noAnswers = counts.sessions === 0;
  const avgRaw = tokens.saved_percent < 100 ? tokens.average_pack_tokens / Math.max(0.0001, 1 - tokens.saved_percent / 100) : 0;

  return (
    <div className="page page--overview">
      <header className="hero">
        <div className="hero__text">
          <p className="hero__eyebrow">
            AEO campaigns{w.brand ? ` · ${w.brand}` : ""}
            {config.brand?.domain ? ` · ${config.brand.domain}` : ""}
          </p>
          <TextReveal as="h1" className="hero__title" text={`What AI engines say about ${w.brand}.`} stagger={45} />
          <p className="hero__desc">
            {noCampaigns ? (
              <>Create a campaign with the facts you want engines to state. Memoripy then checks every answer against them.</>
            ) : noAnswers ? (
              <>Your campaigns are set. Read new answers and Memoripy compares what each engine says with your facts.</>
            ) : (
              <>
                {fmtInt(counts.active)} facts and claims across {fmtInt(data.projects.length)} {data.projects.length === 1 ? "campaign" : "campaigns"}, from{" "}
                {fmtInt(counts.sessions)} answers. Every claim keeps the engine's exact words.
              </>
            )}
          </p>
        </div>
        <div className="hero__actions">
          {noCampaigns ? (
            config.canEdit && (
              <Button icon={<IconCampaign />} onClick={() => navigate("campaigns", { new: "1" })}>
                Create a campaign
              </Button>
            )
          ) : noAnswers ? (
            config.isOwner && (
              <Button icon={<IconSessions />} onClick={() => navigate("sessions")}>
                Read new answers
              </Button>
            )
          ) : (
            <>
              <Button variant="secondary" icon={<IconRecall />} onClick={() => navigate("recall")}>
                Ask about {w.brand}
              </Button>
              <Button icon={<IconMap />} onClick={() => navigate("map")}>
                Open the map
              </Button>
            </>
          )}
        </div>
      </header>

      <section className="stats" aria-label="Totals">
        <Stat label="Facts and claims" value={counts.memories} sub={<>{fmtInt(counts.active)} in use · {fmtInt(counts.superseded)} replaced</>} />
        <Stat label="Answers read" value={counts.sessions} sub={<>{fmtCompact(tokens.raw_session_tokens)} tokens of answers</>} />
        <Stat label="Campaigns" value={data.projects.length} sub={<>{fmtInt(counts.evidence)} quotes kept</>} />
        {tokens.raw_session_tokens > 0 ? (
          <Stat
            label="Tokens saved"
            value={tokens.saved_percent}
            suffix="%"
            fraction
            sub={
              <>
                {fmtInt(tokens.average_pack_tokens)} per pack{avgRaw ? <> vs {fmtCompact(avgRaw)} raw</> : null}
              </>
            }
          />
        ) : (
          <Card className="stat">
            <p className="stat__label">Tokens saved</p>
            <p className="stat__value stat__value--none">—</p>
            <p className="stat__sub">Shown once answers are read</p>
          </Card>
        )}
      </section>

      <div className="overview-grid overview-grid--b">
        <ActionsSummary count={data.actions} />
        <ValueSummary />
      </div>

      <div className="overview-grid">
        <VerdictByEngine />
        <div className="overview-side">
          <WeekSummary changes={data.recent_changes} />
          <Notices data={data} />
        </div>
      </div>

      <div className="overview-grid overview-grid--b">
        <RecentChanges changes={data.recent_changes} projectNames={projectNames} />
        <KindBreakdown byKind={counts.by_kind} />
      </div>

      <section className="section" aria-labelledby="projects-h">
        <div className="section__head">
          <h2 id="projects-h" className="section__title">
            Campaigns
          </h2>
          <p className="section__desc">
            <Link to="campaigns">{config.canEdit ? "Manage campaigns" : "See campaigns"}</Link>
          </p>
        </div>
        {noCampaigns ? (
          <EmptyState
            icon={<IconCampaign />}
            title="No campaigns yet"
            text="Create a campaign with the facts you want engines to state."
            action={
              config.canEdit && (
                <Button variant="secondary" size="sm" onClick={() => navigate("campaigns", { new: "1" })}>
                  Create a campaign
                </Button>
              )
            }
          />
        ) : (
          <ul className="projects">
            {data.projects.map((p) => (
              <Card key={p.id} as="li" interactive>
                <CardHeader
                  icon={<IconCampaign />}
                  title={
                    <Link to="map" params={{ project: p.id }}>
                      {p.name}
                    </Link>
                  }
                  description={`${fmtInt(p.sessions)} answers read`}
                  action={<IconArrowRight className="muted-icon" />}
                />
                <CardContent>
                  <dl className="project-stats">
                    <div>
                      <dt>Facts and claims</dt>
                      <dd>{fmtInt(p.memories)}</dd>
                    </div>
                    <div>
                      <dt>Answers</dt>
                      <dd>{fmtInt(p.sessions)}</dd>
                    </div>
                    <div>
                      <dt>Last answer</dt>
                      <dd>{fmtAgo(p.last_seen)}</dd>
                    </div>
                  </dl>
                </CardContent>
              </Card>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

/** The latest actions that went live, with what each engine did after them. */
function ActionsSummary({ count }: { count?: number }) {
  const list = useLoad((s) => api.actions({}, s), "overview-actions");
  const items = (list.data?.items ?? [])
    .filter((a) => a.status !== "declined")
    .sort((a, b) => (b.live_at ?? "").localeCompare(a.live_at ?? ""))
    .slice(0, 3);
  return (
    <Card as="section" aria-labelledby="ov-actions-h">
      <CardHeader
        titleAs="h2"
        title={<span id="ov-actions-h">Latest actions</span>}
        description={`${count != null ? `${fmtInt(count)} actions in memory. ` : ""}Changes you made for AI engines, and what moved after them`}
        action={
          <Link to="actions" className="card-link">
            All actions
          </Link>
        }
      />
      {list.error && !list.data ? (
        <ErrorNote error={list.error} onRetry={list.reload} />
      ) : !list.data ? (
        <Loading label="Loading actions">
          <Skeleton height={90} radius={10} />
        </Loading>
      ) : items.length === 0 ? (
        <p className="muted">No actions yet. Act on an opportunity in the host app and it shows up here.</p>
      ) : (
        <ul className="ov-actions">
          {items.map((a) => (
            <li key={a.id}>
              <Link to="actions" params={{ action: a.id }} className="ov-actions__row">
                <span className="ov-actions__title">{a.title}</span>
                <span className="ov-actions__meta">{a.live_at ? `Live ${fmtAgo(a.live_at)}` : "Not live yet"}</span>
                <span className="ov-actions__engines">
                  {a.engines.slice(0, 3).map((e) => (
                    <ImpactBadge key={e.engine} e={e} />
                  ))}
                  {a.engines.length > 3 && <span className="muted">+{a.engines.length - 3}</span>}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

/** Observed value only: tracked AI visits → conversions → revenue, labelled as a floor. */
function ValueSummary() {
  const value = useLoad((s) => api.value(null, s), "overview-value");
  const v = value.data;
  return (
    <Card as="section" aria-labelledby="ov-value-h">
      <CardHeader
        titleAs="h2"
        title={<span id="ov-value-h">Observed value</span>}
        description="AI-Recommended (tracked), a floor"
        action={
          <Link to="value" className="card-link">
            Value
          </Link>
        }
      />
      {value.error && !v ? (
        <ErrorNote error={value.error} onRetry={value.reload} />
      ) : !v ? (
        <Loading label="Loading value">
          <Skeleton height={90} radius={10} />
        </Loading>
      ) : !v.sources.pixel && !v.sources.ga4 && !v.sources.shopify ? (
        <p className="muted">Connect your website in the host app’s settings to count visits from AI engines.</p>
      ) : (
        <>
          <dl className="funnel">
            <div>
              <dt>AI visits</dt>
              <dd>
                <NumberTicker value={v.observed.visits} />
              </dd>
            </div>
            <div>
              <dt>Conversions</dt>
              <dd>
                <NumberTicker value={v.observed.conversions} />
              </dd>
            </div>
            <div>
              <dt>Revenue</dt>
              <dd>{money(v.observed.revenue, v.currency)}</dd>
            </div>
          </dl>
          {v.breakage.status !== "ok" && v.breakage.message && <p className="ov-breakage">{v.breakage.message}</p>}
        </>
      )}
    </Card>
  );
}

function money(n: number, currency: string | null) {
  if (!currency) return fmtInt(n);
  try {
    return new Intl.NumberFormat("en", { style: "currency", currency, maximumFractionDigits: 0 }).format(n);
  } catch {
    return `${fmtInt(n)} ${currency}`;
  }
}

const VERDICTS: (Verdict | "none")[] = ["current", "outdated", "wrong", "none"];

/** For each engine: how many of its claims about the brand are current, outdated or wrong. */
function VerdictByEngine() {
  const w = useWords();
  const list = useLoad((s) => api.memories({ limit: 500 }, s), "aeo-verdicts");
  const rows = useMemo(() => {
    const by = new Map<string, Record<Verdict | "none", number>>();
    for (const m of list.data?.items ?? []) {
      if (!isClaimCard(m) || m.status === "superseded" || m.status === "retracted") continue;
      const engine = m.speaker ?? appLabel(m.app);
      const r = by.get(engine) ?? { current: 0, outdated: 0, wrong: 0, none: 0 };
      r[m.verdict ?? "none"] += 1;
      by.set(engine, r);
    }
    return [...by.entries()]
      .map(([engine, r]) => ({ engine, r, total: VERDICTS.reduce((t, v) => t + r[v], 0) }))
      .sort((a, b) => b.r.wrong + b.r.outdated - (a.r.wrong + a.r.outdated) || b.total - a.total);
  }, [list.data]);
  const max = Math.max(1, ...rows.map((r) => r.total));
  return (
    <Card as="section" aria-labelledby="verdicts-h">
      <CardHeader
        titleAs="h2"
        title={<span id="verdicts-h">What engines say about {w.brand}</span>}
        description="Each engine's current claims, checked against your campaigns' facts."
      />
      <ul className="verdict-key" aria-label="Verdicts">
        {VERDICTS.map((v) => (
          <li key={v}>
            <VerdictShape verdict={v === "none" ? null : v} />
            {v === "none" ? "No verdict" : VERDICT_LABEL[v]}
          </li>
        ))}
      </ul>
      {list.error && !list.data ? (
        <ErrorNote error={list.error} onRetry={list.reload} />
      ) : !list.data ? (
        <Loading label="Loading claims">
          <div style={{ display: "grid", gap: 12 }}>
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} height={14} />
            ))}
          </div>
        </Loading>
      ) : rows.length === 0 ? (
        <p className="muted">No engine claims yet. Read new answers to see what engines say.</p>
      ) : (
        <ul className="engines">
          {rows.map(({ engine, r, total }) => (
            <li key={engine} className="engines__row">
              <span className="engines__name">{engine}</span>
              <span className="engines__bar" style={{ width: `${(total / max) * 100}%` }} aria-hidden="true">
                {VERDICTS.filter((v) => r[v] > 0).map((v) => (
                  <span key={v} className={`engines__seg engines__seg--${v}`} style={{ flexGrow: r[v], background: verdictVar(v === "none" ? null : v) }} />
                ))}
              </span>
              <span className="engines__nums">
                {VERDICTS.filter((v) => r[v] > 0).map((v) => (
                  <span key={v} className="engines__num" title={v === "none" ? "No verdict" : VERDICT_LABEL[v]}>
                    <VerdictShape verdict={v === "none" ? null : v} size={10} />
                    {r[v]}
                    <span className="sr-only"> {v === "none" ? "without verdict" : VERDICT_LABEL[v].toLowerCase()}</span>
                  </span>
                ))}
              </span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
