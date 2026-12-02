import { useEffect, useState } from "react";
import type { Kind, ProjectSummary, RecallItem, RecallResult } from "../types";
import { api, isMock } from "../api";
import { KIND_LABEL, LANE_LABEL, appLabel, isTruthCard, kindVar, humanize } from "../lib/kinds";
import { useWords } from "../lib/words";
import { VerdictShape, TruthShape } from "../components/Chips";
import { fmtDate, fmtInt } from "../lib/format";
import { navigate } from "../lib/router";
import { PageHeader, ErrorNote } from "../components/PageHeader";
import { TokenCompare } from "../components/TokenCompare";
import { ProjectPicker } from "../components/ProjectPicker";
import { TextField } from "../vendor/affectui/text-field-clean";
import { Button } from "../vendor/affectui/button-clean";
import { ToolCallCard, ToolCallGroup } from "../vendor/affectui/tool-call-card-clean";
import { CodeBlock } from "../vendor/affectui/code-block-clean";
import { ThinkingLoader } from "../vendor/affectui/thinking-loader-clean";
import { EmptyState } from "../vendor/affectui/empty-state-clean";
import { Card, CardHeader } from "../vendor/affectui/card-clean";
import { IconAlert, IconRecall } from "../icons";

const GENERIC: { q: string; project?: string }[] = [
  { q: "What must I never do?" },
  { q: "Which database do we use?" },
  { q: "How do I deploy?" },
  { q: "What did we decide about tests?" },
];
// The mock store has these projects; real stores get the generic questions above.
const MOCK_SUGGESTIONS: { q: string; project?: string }[] = [
  { q: "What database does shop use now?", project: "shop" },
  { q: "What must I never do?" },
  { q: "How do I release memoripy?", project: "memoripy" },
  { q: "Which model writes chatterbox replies?", project: "chatterbox" },
];

type Ask = { q: string; project: string | null; n: number };

function aeoSuggestions(brand: string) {
  return [
    { q: `What does ChatGPT say about ${brand}'s pricing?` },
    { q: `Is ${brand} available in the UAE?` },
    { q: `What do engines get wrong about ${brand}?` },
    { q: `What is ${brand}?` },
  ];
}

export function RecallScreen({ params, projects }: { params: URLSearchParams; projects: ProjectSummary[] }) {
  const w = useWords();
  const initialQ = params.get("q") ?? "";
  const initialProject = params.get("project");
  const [text, setText] = useState(initialQ);
  const [project, setProject] = useState<string>(initialProject ?? "all");
  const [ask, setAsk] = useState<Ask | null>(initialQ ? { q: initialQ, project: initialProject, n: 0 } : null);
  const [result, setResult] = useState<RecallResult | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!ask) return;
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    api
      .recall(ask.q, ask.project, ctrl.signal)
      .then((r) => {
        setResult(r);
        setLoading(false);
      })
      .catch((e: Error) => {
        if (e.name === "AbortError") return;
        setError(e);
        setLoading(false);
      });
    return () => ctrl.abort();
  }, [ask]);

  const run = (q: string, p: string) => {
    const query = q.trim();
    if (!query) return;
    const proj = p === "all" ? null : p;
    setAsk((a) => ({ q: query, project: proj, n: (a?.n ?? 0) + 1 }));
    navigate("recall", { q: query, project: proj }, true);
  };

  return (
    <div className="page page--recall">
      <PageHeader
        title="Recall"
        description={
          w.aeo
            ? `Ask what engines say about ${w.brand}. Memoripy finds the facts and claims that apply, says why each was picked, and builds a small pack instead of every raw answer.`
            : "Ask what an agent would get. Memoripy finds the memories that apply, says why each one was picked, and builds the small pack the agent receives instead of the whole history."
        }
      />

      <form
        className="recall-form"
        role="search"
        onSubmit={(e) => {
          e.preventDefault();
          run(text, project);
        }}
      >
        <div className="recall-form__row">
          <TextField
            size="lg"
            className="recall-form__field"
            aria-label="Question"
            placeholder={w.recallPlaceholder}
            prefix={<IconRecall />}
            value={text}
            onChange={(e) => setText(e.target.value)}
            clearable
            autoFocus={!initialQ}
          />
          <Button type="submit" size="lg" loading={loading} disabled={!text.trim()}>
            Recall
          </Button>
        </div>
        <div className="recall-form__row recall-form__row--opts">
          <span className="recall-form__label" aria-hidden="true">
            {w.aeo ? "In" : "As if working in"}
          </span>
          <ProjectPicker
            projects={projects}
            ariaLabel={w.aeo ? "Campaign" : "As if working in project"}
            allLabel={w.anyProject}
            value={project}
            onChange={(v) => {
              setProject(v);
              if (ask) run(text || ask.q, v);
            }}
          />
        </div>
        <div className="suggest" aria-label="Try one">
          {(w.aeo ? aeoSuggestions(w.brand) : isMock() ? MOCK_SUGGESTIONS : GENERIC).map((s: { q: string; project?: string }) => (
            <button
              key={s.q}
              type="button"
              className="suggest__chip"
              onClick={() => {
                setText(s.q);
                const p = s.project && projects.some((x) => x.id === s.project) ? s.project : "all";
                setProject(p);
                run(s.q, p);
              }}
            >
              {s.q}
            </button>
          ))}
        </div>
      </form>

      {error ? (
        <ErrorNote error={error} onRetry={() => ask && setAsk({ ...ask, n: ask.n + 1 })} />
      ) : loading && !result ? (
        <div className="recall-wait">
          <ThinkingLoader phases={["Searching memory", "Ranking by lane", "Building the pack"]} interval={320} />
        </div>
      ) : result ? (
        <Results result={result} loading={loading} projectNames={Object.fromEntries(projects.map((p) => [p.id, p.name]))} />
      ) : (
        <EmptyState
          icon={<IconRecall />}
          title={w.aeo ? `Ask what engines say about ${w.brand}` : "Ask a question your agent would ask"}
          text={
            w.aeo
              ? "Recall searches your campaigns' facts and every engine's claims, and shows the exact pack it would hand over."
              : "Recall runs the same search an agent runs at the start of a session, so you can see exactly what it would be told."
          }
        />
      )}
    </div>
  );
}

function Results({ result, loading, projectNames }: { result: RecallResult; loading: boolean; projectNames: Record<string, string> }) {
  const w = useWords();
  const unit = (n: number) => (w.aeo ? (n === 1 ? "fact or claim" : "facts and claims") : n === 1 ? "memory" : "memories");
  const maxHits = Math.max(1, ...result.lanes.map((l) => l.hits));
  return (
    <div className="recall-results" data-loading={loading || undefined} aria-busy={loading}>
      <div className="recall-results__main">
        <div className="recall-summary">
          <p className="recall-summary__line">
            {result.abstained ? "Not enough evidence" : `${result.items.length} ${unit(result.items.length)} recalled`}
            <span className="muted"> · {fmtInt(result.timing_ms)} ms</span>
          </p>
          <ul className="lanes" aria-label="Retrieval lanes">
            {result.lanes.map((l) => (
              <li key={l.lane} className="lanes__row" data-zero={l.hits === 0 || undefined}>
                <span className="lanes__name">{humanize(l.lane, LANE_LABEL)}</span>
                <span className="lanes__track" aria-hidden="true">
                  <span className="lanes__bar" style={{ width: `${(l.hits / maxHits) * 100}%` }} />
                </span>
                <span className="lanes__num">{l.hits}</span>
              </li>
            ))}
          </ul>
        </div>

        {result.abstained && (
          <div className="abstain" role="status">
            <IconAlert />
            <div>
              <p className="abstain__title">Memoripy won't guess here</p>
              <p className="abstain__text">No stored memory supports an answer. The pack tells the agent to ask you instead of making something up.</p>
            </div>
          </div>
        )}

        {result.items.length > 0 && (
          <ToolCallGroup label={`Recalled ${result.items.length} ${unit(result.items.length)}`} duration={result.timing_ms} defaultOpen key={result.query}>
            {result.items.map((item, i) => (
              <ToolCallCard
                key={item.memory_id}
                name={
                  w.aeo
                    ? item.action
                      ? `action · ${item.action.status}`
                      : isTruthCard(item)
                        ? "truth"
                        : `${(item.speaker ?? appLabel(item.app)).toLowerCase()} · ${item.verdict ?? "no verdict"}`
                    : KIND_LABEL[item.kind].toLowerCase()
                }
                summary={item.statement}
                status="success"
                icon={w.aeo ? isTruthCard(item) ? <TruthShape size={14} /> : <VerdictShape verdict={item.verdict} size={14} /> : <KindIcon kind={item.kind} />}
                defaultOpen={i === 0}
                args={{ found_by: item.found_by.join(", "), tier: item.tier, score: Number(item.score.toPrecision(3)), [w.aeo ? "campaign" : "applies_to"]: item.project_ids.length ? item.project_ids.map((p) => projectNames[p] ?? p).join(", ") : w.aeo ? "none" : "everywhere" }}
                result={resultText(item)}
                maxCodeHeight={260}
              />
            ))}
          </ToolCallGroup>
        )}
      </div>

      <div className="recall-results__side">
        <Card>
          <TokenCompare
            pack={result.pack.tokens}
            baseline={result.baseline.tokens}
            baselineLabel={result.baseline.label}
            eyebrow={w.aeo ? "The pack, compared with the raw answers" : undefined}
            rawNoun={w.aeo ? "raw answers" : undefined}
          />
        </Card>
        <Card className="pack-card">
          <CardHeader
            titleAs="h2"
            title={w.aeo ? "The pack" : "What the agent receives"}
            description={w.aeo ? "This exact text is what Memoripy hands over, with ids it can cite." : "This exact text goes into the agent's context, with ids it can cite."}
          />
          <CodeBlock code={result.pack.markdown} filename="context-pack.md" language="md" wrap maxHeight={440} />
        </Card>
      </div>
    </div>
  );
}

function resultText(item: RecallItem): string {
  const lines = [`Why: ${item.why}`];
  item.evidence.slice(0, 2).forEach((e) => {
    const who = item.speaker ? item.speaker : e.speaker === "assistant" ? "Assistant" : e.speaker && e.speaker !== "owner" && e.speaker !== "you" ? e.speaker : "You";
    const where = [e.app && !item.speaker ? appLabel(e.app) : null, fmtDate(e.occurred_at)].filter(Boolean).join(", ");
    const quote = e.span ? e.excerpt.slice(e.span[0], e.span[1]) : e.excerpt;
    lines.push("", `${who} (${where}):`, `“${quote}”`);
  });
  return lines.join("\n");
}

function KindIcon({ kind }: { kind: Kind }) {
  const fill = kindVar(kind);
  return (
    <svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true">
      {kind === "constraint" ? (
        <rect x={-4.2} y={-4.2} width={8.4} height={8.4} rx={1.2} transform="rotate(45)" style={{ fill }} />
      ) : kind === "decision" ? (
        <rect x={-5} y={-5} width={10} height={10} rx={2.6} style={{ fill }} />
      ) : (
        <circle r={5.2} style={{ fill }} />
      )}
    </svg>
  );
}
