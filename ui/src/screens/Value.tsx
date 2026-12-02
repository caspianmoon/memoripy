import { useMemo, useState } from "react";
import type { ProjectSummary, ValueReport } from "../types";
import { api } from "../api";
import { useDataVersion, useLoad } from "../lib/hooks";
import { fmtDate, fmtInt } from "../lib/format";
import { PageHeader, ErrorNote } from "../components/PageHeader";
import { ProjectPicker } from "../components/ProjectPicker";
import { BarChart, LineChart } from "../components/Charts";
import { RefreshProgress, money } from "./Actions";
import { Card, CardHeader } from "../vendor/affectui/card-clean";
import { Badge } from "../vendor/affectui/badge-clean";
import { EmptyState } from "../vendor/affectui/empty-state-clean";
import { Loading, Skeleton } from "../vendor/affectui/skeleton-clean";
import { NumberTicker } from "../vendor/affectui/number-ticker";
import { IconAlert, IconArrowRight } from "../icons";

export function ValueScreen({ projects }: { projects: ProjectSummary[] }) {
  const version = useDataVersion();
  const [campaign, setCampaign] = useState("all");
  const project = campaign === "all" ? null : campaign;
  const value = useLoad((s) => api.value(project, s), `value:${project}:${version}`);
  const v = value.data;

  return (
    <div className="page page--value">
      <PageHeader
        title="Value"
        description="What AI engines sent your way. Three columns that are never added together: what was tracked, what customers say, and what is modelled."
        actions={<RefreshProgress />}
      />
      <div className="toolbar">
        <ProjectPicker projects={projects} value={campaign} onChange={setCampaign} allLabel="All campaigns" ariaLabel="Campaign" />
      </div>

      {value.error && !v ? (
        <ErrorNote error={value.error} onRetry={value.reload} />
      ) : !v ? (
        <Loading label="Loading value" className="value-cols">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} height={220} radius={12} />
          ))}
        </Loading>
      ) : !v.sources.pixel && !v.sources.ga4 && !v.sources.shopify ? (
        <EmptyState
          icon={<IconArrowRight />}
          title="Connect your website first"
          text="In the host app’s website settings, add its pixel or connect GA4. Then visits that arrive from AI engines are counted here. Tracked visits are a floor: apps and copied links arrive without a referrer."
        />
      ) : (
        <ValueBody v={v} />
      )}
    </div>
  );
}

function ValueBody({ v }: { v: ValueReport }) {
  const o = v.observed;
  const rate = o.visits > 0 ? (o.conversions / o.visits) * 100 : 0;
  const maxVisits = Math.max(1, ...o.by_engine.map((e) => e.visits));
  const weeks = o.weekly;
  const history = v.pipeline.history;
  const engines = useMemo(() => [...o.by_engine].sort((a, b) => b.visits - a.visits), [o.by_engine]);

  return (
    <>
      {v.breakage.status !== "ok" && (
        <div className="breakage" role="status">
          <IconAlert />
          <div>
            <p className="breakage__title">{v.breakage.status === "drop" ? "Tracked AI visits dropped sharply" : "No tracked AI visits lately"}</p>
            <p className="breakage__text">{v.breakage.message ?? "Check that tracking still runs on every page."}</p>
          </div>
        </div>
      )}

      <p className="value-rule muted">Three columns, never added together.</p>
      <div className="value-cols">
        <Card as="section" className="value-col value-col--observed" aria-labelledby="obs-h">
          <CardHeader
            titleAs="h2"
            title={<span id="obs-h">Observed</span>}
            description="AI-Recommended (tracked)"
            action={<Badge tone="info">A floor</Badge>}
          />
          <dl className="funnel">
            <div>
              <dt>AI visits</dt>
              <dd>
                <NumberTicker value={o.visits} />
              </dd>
            </div>
            <div>
              <dt>Conversions</dt>
              <dd>
                <NumberTicker value={o.conversions} />
                <span className="funnel__rate">{rate.toFixed(1)}% of visits</span>
              </dd>
            </div>
            <div>
              <dt>Revenue</dt>
              <dd>{money(o.revenue, v.currency)}</dd>
            </div>
          </dl>
          <p className="value-col__note">Only visits that arrived with an AI engine as the referrer. The real number is higher.</p>
        </Card>
        <Card as="section" className="value-col value-col--soon" aria-labelledby="self-h">
          <CardHeader titleAs="h2" title={<span id="self-h">Self-reported</span>} description="What customers say brought them" action={<Badge>Coming soon</Badge>} />
          <p className="value-col__soon">
            Answers to “How did you hear about us?” that name an AI engine. Shown on its own, never added to the tracked column.
          </p>
        </Card>
        <Card as="section" className="value-col value-col--soon" aria-labelledby="mod-h">
          <CardHeader titleAs="h2" title={<span id="mod-h">Modelled</span>} description="Labelled estimates" action={<Badge>Coming soon</Badge>} />
          <p className="value-col__soon">An estimate of AI visits that arrive without a referrer, always labelled as modelled and kept apart from what was tracked.</p>
        </Card>
      </div>

      <div className="overview-grid">
        <Card as="section" aria-labelledby="weeks-h">
          <CardHeader titleAs="h2" title={<span id="weeks-h">Tracked AI visits, last 26 weeks</span>} description="Hover a week for its conversions and revenue." />
          {weeks.length ? (
            <BarChart
              ariaLabel="Tracked AI visits per week, last 26 weeks"
              labels={weeks.map((w) => w.week)}
              values={weeks.map((w) => w.visits)}
              color="var(--series-1)"
              readout={(i) => (
                <>
                  <p>{fmtInt(weeks[i].visits)} AI visits</p>
                  <p>{fmtInt(weeks[i].conversions)} conversions</p>
                  <p>{money(weeks[i].revenue, v.currency)} revenue</p>
                </>
              )}
            />
          ) : (
            <p className="muted">No weeks with tracked AI visits yet.</p>
          )}
        </Card>
        <Card as="section" aria-labelledby="by-engine-h">
          <CardHeader titleAs="h2" title={<span id="by-engine-h">By engine</span>} description="Tracked AI visits and what followed them" />
          <table className="by-engine">
            <thead>
              <tr>
                <th scope="col">Engine</th>
                <th scope="col">Visits</th>
                <th scope="col" className="num">
                  Conv.
                </th>
                <th scope="col" className="num">
                  Revenue
                </th>
              </tr>
            </thead>
            <tbody>
              {engines.map((e) => (
                <tr key={e.engine}>
                  <th scope="row">{e.engine_label}</th>
                  <td>
                    <span className="by-engine__bar">
                      <span style={{ width: `${(e.visits / maxVisits) * 100}%` }} />
                    </span>
                    <span className="by-engine__num">{fmtInt(e.visits)}</span>
                  </td>
                  <td className="num">{fmtInt(e.conversions)}</td>
                  <td className="num">{money(e.revenue, v.currency)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>

      <div className="overview-grid overview-grid--b">
        <Card as="section" aria-labelledby="pipe-h">
          <CardHeader
            titleAs="h2"
            title={<span id="pipe-h">HubSpot pipeline from AI referrals</span>}
            description={v.pipeline.connected ? "Contacts and deals whose first visit came from an AI engine" : "Not connected"}
            action={v.pipeline.connected ? <Badge tone="success" dot>Connected</Badge> : undefined}
          />
          {v.pipeline.connected ? (
            <>
              <dl className="pipeline">
                <div>
                  <dt>Contacts</dt>
                  <dd>{fmtInt(v.pipeline.contacts)}</dd>
                </div>
                <div>
                  <dt>Deals</dt>
                  <dd>{fmtInt(v.pipeline.deals)}</dd>
                </div>
                <div>
                  <dt>Open</dt>
                  <dd>{fmtInt(v.pipeline.open)}</dd>
                </div>
                <div>
                  <dt>Won</dt>
                  <dd>{fmtInt(v.pipeline.won)}</dd>
                </div>
              </dl>
              {history.length > 1 && (
                <LineChart
                  ariaLabel="HubSpot AI-referral deals over time, open and won"
                  height={180}
                  labels={history.map((h) => h.day)}
                  series={[
                    { key: "open", label: "Open", color: "var(--series-1)", values: history.map((h) => h.open) },
                    { key: "won", label: "Won", color: "var(--series-2)", values: history.map((h) => h.won) },
                  ]}
                />
              )}
            </>
          ) : (
            <p className="muted">Connect HubSpot in the host app’s integrations to see contacts and deals that came from AI referrals.</p>
          )}
        </Card>
        <Card as="section" aria-labelledby="src-h">
          <CardHeader titleAs="h2" title={<span id="src-h">Sources</span>} description="Where these numbers come from" />
          <ul className="sources">
            {(
              [
                ["pixel", "Tracking pixel", "AI visits and conversions on your site"],
                ["ga4", "Google Analytics 4", "AI referral sessions"],
                ["shopify", "Shopify", "Orders and revenue"],
                ["hubspot", "HubSpot", "AI-referral contacts and deals"],
              ] as const
            ).map(([key, label, what]) => (
              <li key={key}>
                <span className="sources__name">{label}</span>
                <span className="muted sources__what">{what}</span>
                {v.sources[key] ? <Badge tone="success" dot>Connected</Badge> : <Badge>Not connected</Badge>}
              </li>
            ))}
          </ul>
          {v.notes.length > 0 && (
            <ul className="value-notes">
              {v.notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          )}
          {history.length > 0 && <p className="muted value-asof">Pipeline as of {fmtDate(history[history.length - 1].day)}.</p>}
        </Card>
      </div>
    </>
  );
}
