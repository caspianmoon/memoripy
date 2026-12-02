import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { Kind, MemoryCard, ProjectSummary, Session, Verdict } from "../types";
import { api } from "../api";
import { useDataVersion, useLoad, useReducedMotion, bumpData } from "../lib/hooks";
import { KINDS, KIND_HINT, KIND_LABEL, VERDICT_HINT, VERDICT_LABEL, appLabel, isClaimCard, isTruthCard, kindVar } from "../lib/kinds";
import { useWords } from "../lib/words";
import { fmtDate, fmtInt } from "../lib/format";
import { navigate } from "../lib/router";
import { buildModel, PERSONAL_HUB, type Filters, type NodeFacts, type SimNode } from "../map/model";
import { ImpactBadge } from "../components/Impact";
import { ForceGraph, type GraphHandle, type HoverInfo } from "../map/ForceGraph";
import { MemoryPanel } from "../map/MemoryPanel";
import { SegmentedControl } from "../vendor/affectui/segmented-control-clean";
import { FilterMenu } from "../vendor/affectui/filter-menu-clean";
import { Switch } from "../vendor/affectui/switch-clean";
import { TextField } from "../vendor/affectui/text-field-clean";
import { Button } from "../vendor/affectui/button-clean";
import { Tooltip } from "../vendor/affectui/tooltip-clean";
import { EmptyState } from "../vendor/affectui/empty-state-clean";
import { GridBackground } from "../vendor/affectui/grid-background";
import { ThinkingLoader } from "../vendor/affectui/thinking-loader-clean";
import { AppBadge, KindChip, KindDot, ProjectTag, StatusBadge, TruthBadge, TruthShape, VerdictBadge, VerdictShape } from "../components/Chips";
import { Select } from "../vendor/affectui/select-clean";
import { Badge } from "../vendor/affectui/badge-clean";
import { ErrorNote } from "../components/PageHeader";
import { ProjectPicker } from "../components/ProjectPicker";
import { IconFilter, IconFit, IconList, IconMap, IconMinus, IconPlus, IconRecall, IconSessions } from "../icons";

type View = "map" | "list";

export function MapScreen({ params, projects }: { params: URLSearchParams; projects: ProjectSummary[] }) {
  const project = params.get("project");
  const selectedId = params.get("memory");
  const view: View = params.get("view") === "list" ? "list" : "map";
  const version = useDataVersion();
  const [nonce, setNonce] = useState(0);
  const graph = useLoad((s) => api.graph(project, s), `graph:${project}:${version}:${nonce}`);
  const cards = useLoad((s) => api.memories({ project, limit: 500 }, s), `cards:${project}:${version}:${nonce}`);
  const w = useWords();
  const aeo = w.aeo;
  // AEO: answers give each quote its prompt
  const answers = useLoad((s) => (aeo ? api.sessions(project, s) : Promise.resolve(null)), `answers:${aeo}:${project}:${version}`);
  // AEO: a truth is labelled on the map by its campaign message's short subject ("Pro plan price")
  const campaignList = useLoad((s) => (aeo ? api.campaigns(s).catch(() => null) : Promise.resolve(null)), `campaign-subjects:${aeo}:${version}`);
  const subjectByMessage = useMemo(() => {
    const m = new Map<string, string>();
    for (const c of campaignList.data?.campaigns ?? []) for (const msg of c.messages) m.set(msg.id, msg.subject);
    return m;
  }, [campaignList.data]);
  const reduced = useReducedMotion();
  const [engine, setEngine] = useState("all");

  const [kindFilter, setKindFilter] = useState<string[]>([]);
  const [statusFilter, setStatusFilter] = useState<string[]>([]);
  const [showSessions, setShowSessions] = useState(params.get("sessions") === "1");
  const [focusKind, setFocusKind] = useState<string | null>(null);
  const [hover, setHover] = useState<HoverInfo>(null);
  const [query, setQuery] = useState("");
  const [filtersOpen, setFiltersOpen] = useState(false);
  const positions = useRef(new Map<string, { x: number; y: number }>());
  const graphRef = useRef<GraphHandle>(null);
  const canvasRef = useRef<HTMLDivElement>(null);

  const projectNames = useMemo(() => {
    const names: Record<string, string> = {};
    for (const p of projects) names[p.id] = p.name;
    for (const n of graph.data?.nodes ?? []) if (n.type === "project" && !names[n.id]) names[n.id] = n.label;
    return names;
  }, [projects, graph.data]);

  const cardById = useMemo(() => new Map((cards.data?.items ?? []).map((c) => [c.memory_id, c])), [cards.data]);
  const sessionById = useMemo(() => new Map((answers.data?.items ?? []).map((a) => [a.session_id, a])), [answers.data]);

  /** AEO: truth or claim, verdict, engine and campaign message for a memory */
  const factsOf = useCallback(
    (id: string): NodeFacts | null => {
      const c = cardById.get(id);
      if (!c) return null;
      return {
        truth: isTruthCard(c),
        verdict: c.verdict ?? null,
        engine: c.action ? null : (c.speaker ?? (c.app && !isTruthCard(c) ? appLabel(c.app) : null)),
        messageId: c.message_id ?? null,
        action: c.action ?? null,
        label: c.message_id ? (subjectByMessage.get(c.message_id) ?? null) : null,
      };
    },
    [cardById, subjectByMessage],
  );
  const engines = useMemo(() => {
    const set = new Set<string>();
    if (aeo) for (const c of cards.data?.items ?? []) if (isClaimCard(c)) set.add(c.speaker ?? appLabel(c.app));
    return [...set].sort();
  }, [aeo, cards.data]);

  const filters: Filters = useMemo(
    () => ({
      kinds: kindFilter.length ? new Set(kindFilter) : null,
      showReplaced: statusFilter.length === 0 || statusFilter.includes("superseded"),
      showSessions,
      engines: aeo && engine !== "all" ? new Set([engine]) : null,
    }),
    [kindFilter, statusFilter, showSessions, aeo, engine],
  );
  const showActive = statusFilter.length === 0 || statusFilter.includes("active");

  const model = useMemo(() => {
    if (!graph.data) return null;
    // AEO colours depend on /memories (verdict, speaker); wait for it so the map doesn't repaint
    if (aeo && ((!cards.data && !cards.error) || campaignList.loading)) return null;
    const g = showActive ? graph.data : { ...graph.data, nodes: graph.data.nodes.filter((n) => n.type !== "memory" || n.status !== "active") };
    return buildModel(g, filters, positions.current, projectNames, {
      aeo,
      personalLabel: w.personalHub,
      facts: aeo ? (id) => factsOf(id) : undefined,
    });
  }, [graph.data, filters, showActive, projectNames, aeo, cards.data, cards.error, campaignList.loading, factsOf, w.personalHub]);

  const memoryCount = model ? model.nodes.filter((n) => n.type === "memory").length : 0;

  // Counts per legend group in the current scope (before the legend filter)
  const legendCounts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const n of graph.data?.nodes ?? []) {
      if (n.type !== "memory" || (!filters.showReplaced && n.status === "superseded")) continue;
      let key: string = n.kind ?? "other";
      if (aeo) {
        const f = factsOf(n.id);
        if (f && !f.truth && !f.action && filters.engines && !filters.engines.has(f.engine ?? "")) continue;
        key = f?.action ? "action" : f?.truth ? "truth" : (f?.verdict ?? "none");
      }
      c[key] = (c[key] ?? 0) + 1;
    }
    return c;
  }, [graph.data, filters.showReplaced, filters.engines, aeo, factsOf]);
  const legendItems: LegendItem[] = aeo
    ? [
        { key: "truth", label: "Truth", hint: "The brand's own fact, set in a campaign", shape: <TruthShape /> },
        ...(["current", "outdated", "wrong"] as Verdict[]).map((v) => ({ key: v, label: VERDICT_LABEL[v], hint: VERDICT_HINT[v], shape: <VerdictShape verdict={v} /> })),
        { key: "none", label: "No verdict", hint: VERDICT_HINT.none, shape: <VerdictShape verdict={null} /> },
        { key: "action", label: "Action", hint: "A change made for AI engines, filled by its best result", shape: <ActionShape /> },
      ]
    : KINDS.map((k) => ({ key: k, label: KIND_LABEL[k], hint: KIND_HINT[k], shape: <LegendShape kind={k} /> }));

  const searchIds = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (q.length < 2 || !model) return null;
    const ids = new Set<string>();
    for (const n of model.nodes) {
      if (n.type !== "memory") continue;
      const text = (cardById.get(n.id)?.statement ?? n.label).toLowerCase();
      if (text.includes(q)) ids.add(n.id);
    }
    return ids;
  }, [query, model, cardById]);

  const select = useCallback(
    (id: string | null) => {
      const next: Record<string, string | null> = { project, memory: id, view: view === "list" ? "list" : null, sessions: showSessions ? "1" : null };
      navigate("map", next, true);
    },
    [project, view, showSessions],
  );

  // Bring the selected memory into view (the panel covers the right side)
  const lastCentered = useRef<string | null>(null);
  useEffect(() => {
    if (!selectedId || !model || view !== "map") return;
    if (lastCentered.current === selectedId) return;
    if (!model.byId.has(selectedId)) return;
    lastCentered.current = selectedId;
    const id = window.setTimeout(() => graphRef.current?.centerOn(selectedId, 1.25), 60);
    return () => window.clearTimeout(id);
  }, [selectedId, model, view]);
  useEffect(() => {
    if (!selectedId) lastCentered.current = null;
  }, [selectedId]);

  const setProject = (p: string) => navigate("map", { project: p === "all" ? null : p, view: view === "list" ? "list" : null, sessions: showSessions ? "1" : null });
  const setView = (v: string) => navigate("map", { project, memory: selectedId, view: v === "list" ? "list" : null, sessions: showSessions ? "1" : null }, true);

  const activeFilterCount = kindFilter.length + statusFilter.length;
  const panelOpen = Boolean(selectedId);
  const insets = useMemo(() => ({ top: 118, right: panelOpen ? 440 : 64, bottom: 92, left: 24 }), [panelOpen]);
  const replacedBy = selectedId ? model?.replacedBy.get(selectedId) ?? null : null;
  const replaces = selectedId ? model?.replaces.get(selectedId) ?? [] : [];
  const chain = useMemo(() => {
    if (!selectedId || !model) return [];
    const seen = new Set([selectedId]);
    const back: string[] = [];
    let cur = selectedId;
    for (;;) {
      const old = model.replaces.get(cur)?.[0];
      if (!old || seen.has(old)) break;
      seen.add(old);
      back.unshift(old);
      cur = old;
    }
    const fwd: string[] = [];
    cur = selectedId;
    for (;;) {
      const next = model.replacedBy.get(cur);
      if (!next || seen.has(next)) break;
      seen.add(next);
      fwd.push(next);
      cur = next;
    }
    return [...back, selectedId, ...fwd].map((id) => cardById.get(id)).filter((c): c is MemoryCard => !!c);
  }, [selectedId, model, cardById]);

  const searchMatches = useMemo(() => {
    if (!searchIds) return [];
    return [...searchIds].slice(0, 6).map((id) => ({ id, card: cardById.get(id), node: model?.byId.get(id) }));
  }, [searchIds, cardById, model]);

  const toggleKind = (k: string) =>
    setKindFilter((cur) => {
      if (!cur.length) return [k];
      return cur.includes(k) ? cur.filter((x) => x !== k) : [...cur, k];
    });

  const onChanged = useCallback(() => {
    setNonce((n) => n + 1);
    bumpData();
  }, []);

  const unit = aeo ? (memoryCount === 1 ? "fact or claim" : "facts and claims") : memoryCount === 1 ? "memory" : "memories";
  const totalLabel = `${fmtInt(memoryCount)} ${unit}`;
  const hubCount = model ? model.hubs.filter((h) => !h.synthetic).length : 0;

  return (
    <div className="map-screen" data-panel={panelOpen || undefined}>
      <div className="map-top">
        <div className="map-top__row">
          <div className="map-title">
            <h1>Memory map</h1>
            <p>
              {totalLabel}
              {model ? ` · ${hubCount} ${hubCount === 1 ? w.project : w.projects}` : ""}
              {model?.replacedBy.size ? ` · ${model.replacedBy.size} replaced, history kept` : ""}
            </p>
          </div>
          <SegmentedControl
            aria-label="View"
            size="sm"
            variant="tray"
            value={view}
            onChange={setView}
            options={[
              { value: "map", label: "Map", icon: <IconMap /> },
              { value: "list", label: "List", icon: <IconList /> },
            ]}
          />
        </div>
        <div className="map-top__row map-top__row--tools">
          <ProjectPicker projects={projects} value={project ?? "all"} onChange={setProject} allLabel={w.allProjects} ariaLabel={aeo ? "Campaign" : "Project"} />
          {aeo && engines.length > 0 && (
            <Select
              size="sm"
              aria-label="Engine"
              className="engine-select"
              value={engine}
              onChange={(v) => setEngine(v)}
              options={[{ value: "all", label: "All engines" }, ...engines.map((e) => ({ value: e, label: e }))]}
            />
          )}
          <div className="popover-wrap">
            <Button
              variant="secondary"
              size="sm"
              icon={<IconFilter />}
              aria-expanded={filtersOpen}
              aria-controls="map-filters"
              onClick={() => setFiltersOpen((o) => !o)}
            >
              Filters{activeFilterCount ? ` · ${activeFilterCount}` : ""}
            </Button>
            {filtersOpen && (
              <Popover onClose={() => setFiltersOpen(false)} id="map-filters">
                <FilterMenu
                  title="Show on the map"
                  hints={false}
                  value={{ kind: kindFilter, status: statusFilter }}
                  onChange={(v) => {
                    setKindFilter(v.kind ?? []);
                    setStatusFilter(v.status ?? []);
                  }}
                  defaultOpen={["kind", "status"]}
                  groups={[
                    aeo
                      ? { id: "kind", label: "Truth and verdicts", options: legendItems.map((i) => ({ id: i.key, label: i.label })) }
                      : { id: "kind", label: "Kind", options: KINDS.map((k) => ({ id: k, label: KIND_LABEL[k] })) },
                    {
                      id: "status",
                      label: "Status",
                      chipPrefix: "Status: ",
                      options: [
                        { id: "active", label: "Current" },
                        { id: "superseded", label: "Replaced" },
                      ],
                    },
                  ]}
                />
              </Popover>
            )}
          </div>
          {view === "map" && (
            <Switch size="sm" label={w.Sessions} checked={showSessions} onChange={(e) => setShowSessions(e.target.checked)} className="map-switch" />
          )}
          <div className="map-search">
            <TextField
              size="sm"
              type="search"
              aria-label={aeo ? "Find a fact or claim" : "Find a memory"}
              placeholder={aeo ? "Find a fact or claim…" : "Find a memory…"}
              prefix={<IconRecall />}
              value={query}
              clearable
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && searchMatches[0]) {
                  select(searchMatches[0].id);
                  setQuery("");
                }
              }}
            />
            {searchIds && (
              <div className="search-pop" role="group" aria-label="Matching memories">
                {searchMatches.length === 0 ? (
                  <p className="search-pop__empty">No memory matches “{query}”.</p>
                ) : (
                  <>
                    <p className="search-pop__count">
                      {searchIds.size} {searchIds.size === 1 ? "match" : "matches"}
                    </p>
                    {searchMatches.map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        className="search-pop__row"
                        onClick={() => {
                          select(m.id);
                          setQuery("");
                        }}
                      >
                        {aeo ? m.node?.truth ? <TruthShape /> : <VerdictShape verdict={m.node?.verdict} /> : <KindDot kind={m.node?.kind} />}
                        <span>{m.card?.statement ?? m.node?.label}</span>
                      </button>
                    ))}
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {view === "map" ? (
        <div className="map-canvas" ref={canvasRef}>
          <GridBackground className="map-grid" size={44} speed={0} fade={78}>
            <div className="map-fill" />
          </GridBackground>
          {graph.error && !graph.data ? (
            <div className="map-center">
              <ErrorNote error={graph.error} onRetry={graph.reload} />
            </div>
          ) : !model ? (
            <div className="map-center">
              <ThinkingLoader phases={["Loading memories", "Laying out the map"]} interval={900} size="sm" />
            </div>
          ) : memoryCount === 0 && !activeFilterCount ? (
            <div className="map-center">
              {aeo ? (
                <EmptyState
                  icon={<IconMap />}
                  title={projects.length ? "Nothing on the map yet" : "No campaigns yet"}
                  text={
                    projects.length
                      ? "Read new answers, and what engines say about your campaigns shows up here."
                      : "Create a campaign with the facts you want engines to state."
                  }
                  action={
                    projects.length ? (
                      <Button variant="secondary" size="sm" icon={<IconSessions />} onClick={() => navigate("sessions")}>
                        Read new answers
                      </Button>
                    ) : (
                      <Button variant="secondary" size="sm" onClick={() => navigate("campaigns", { new: "1" })}>
                        Create a campaign
                      </Button>
                    )
                  }
                />
              ) : (
                <EmptyState
                  icon={<IconMap />}
                  title="No memories yet"
                  text="Read your Claude Code and Codex sessions, and what your agents learn shows up here."
                  action={
                    <Button variant="secondary" size="sm" icon={<IconSessions />} onClick={() => navigate("sessions")}>
                      Read sessions
                    </Button>
                  }
                />
              )}
            </div>
          ) : (
            <ForceGraph
              ref={graphRef}
              model={model}
              positions={positions.current}
              selectedId={selectedId}
              focusKind={focusKind}
              searchIds={searchIds}
              reducedMotion={reduced}
              insets={insets}
              onSelect={select}
              onHubClick={(id) => setProject(id)}
              onHover={setHover}
              ariaLabel={`Memory map: ${totalLabel} around ${model.hubs.length} hubs. Drag to move, scroll to zoom, plus and minus keys zoom, 0 fits. The List view has the same memories as a table.`}
            />
          )}
          {hover && model && (
            <MapTip
              info={hover}
              cardById={cardById}
              model={model}
              projectNames={projectNames}
              canvas={canvasRef.current}
              sessionById={sessionById}
            />
          )}
          {model && memoryCount > 0 && (
            <>
              <Legend
                items={legendItems}
                counts={legendCounts}
                active={kindFilter}
                onToggle={toggleKind}
                onFocus={setFocusKind}
                showSessions={showSessions}
                sessionLabel={aeo ? "Answer" : "Session"}
              />
              <div className="zoom" role="group" aria-label="Zoom">
                <Tooltip content="Zoom in" shortcut="+" side="left">
                  <button type="button" className="icon-btn icon-btn--raised" aria-label="Zoom in" onClick={() => graphRef.current?.zoomBy(1.35)}>
                    <IconPlus />
                  </button>
                </Tooltip>
                <Tooltip content="Zoom out" shortcut="−" side="left">
                  <button type="button" className="icon-btn icon-btn--raised" aria-label="Zoom out" onClick={() => graphRef.current?.zoomBy(1 / 1.35)}>
                    <IconMinus />
                  </button>
                </Tooltip>
                <Tooltip content="Fit everything" shortcut="0" side="left">
                  <button type="button" className="icon-btn icon-btn--raised" aria-label="Fit everything" onClick={() => graphRef.current?.fit()}>
                    <IconFit />
                  </button>
                </Tooltip>
              </div>
            </>
          )}
        </div>
      ) : (
        <MemoryTable
          cards={cards.data?.items ?? []}
          loading={!cards.data}
          error={cards.error}
          kinds={filters.kinds}
          legendOf={(c) => (aeo ? (c.action ? "action" : isTruthCard(c) ? "truth" : (c.verdict ?? "none")) : c.kind)}
          engineOk={(c) => !filters.engines || !isClaimCard(c) || filters.engines.has(c.speaker ?? appLabel(c.app))}
          showReplaced={filters.showReplaced}
          showActive={showActive}
          query={query}
          projectNames={projectNames}
          selectedId={selectedId}
          onSelect={select}
        />
      )}

      {selectedId && (
        <MemoryPanel
          key={selectedId}
          id={selectedId}
          projectNames={projectNames}
          replacedBy={replacedBy}
          replaces={replaces}
          chain={chain}
          aeo={
            aeo
              ? {
                  cards: cards.data?.items ?? [],
                  sessionById,
                }
              : null
          }
          onClose={() => select(null)}
          onSelect={(id) => select(id)}
          onChanged={onChanged}
        />
      )}
    </div>
  );
}

/* ---------------------------------------------------------------- tooltip */

function MapTip({
  info,
  cardById,
  model,
  projectNames,
  canvas,
  sessionById,
}: {
  info: NonNullable<HoverInfo>;
  cardById: Map<string, MemoryCard>;
  model: NonNullable<ReturnType<typeof buildModel>>;
  projectNames: Record<string, string>;
  canvas: HTMLDivElement | null;
  sessionById: Map<string, Session>;
}) {
  const w = useWords();
  const n: SimNode = info.node;
  const width = canvas?.clientWidth ?? 1000;
  const height = canvas?.clientHeight ?? 700;
  const left = info.x + 18 + 300 > width ? info.x - 18 - 300 : info.x + 18;
  const top = Math.max(12, Math.min(height - 180, info.y - 24));
  let body: ReactNode = null;
  if (n.type === "memory" && n.actionId) {
    const act = cardById.get(n.id)?.action;
    body = (
      <>
        <p className="map-tip__title">{act?.title ?? n.label}</p>
        <p className="map-tip__meta">
          Action · {act?.status ?? "—"} · {act?.live_at ? `live since ${fmtDate(act.live_at)}` : "not live yet"}
        </p>
        {act && act.outcomes.length > 0 && (
          <div className="map-tip__chips map-tip__chips--wrap">
            {act.outcomes.map((o) => (
              <ImpactBadge key={o.engine} e={o} />
            ))}
          </div>
        )}
        <p className="map-tip__hint">Click for its progress, or open it in Actions</p>
      </>
    );
  } else if (n.type === "memory") {
    const c = cardById.get(n.id);
    const next = model.replacedBy.get(n.id);
    const nextCard = next ? cardById.get(next) : undefined;
    const where = c?.project_ids.length ? c.project_ids.map((p) => projectNames[p] ?? p).join(" + ") : n.projectId ? projectNames[n.projectId] ?? n.projectId : w.everywhere;
    const truth = w.aeo && !n.truth && n.messageId ? [...cardById.values()].find((t) => t.message_id === n.messageId && isTruthCard(t) && t.status === "active") : undefined;
    body = (
      <>
        <div className="map-tip__chips">
          {w.aeo ? (
            n.truth ? (
              <TruthBadge />
            ) : (
              <>
                <VerdictBadge verdict={n.verdict} />
                {n.engine && <AppBadge app="engine" label={n.engine} />}
              </>
            )
          ) : (
            <KindChip kind={n.kind ?? "other"} />
          )}
          {n.status && n.status !== "active" && <StatusBadge status={n.status} />}
        </div>
        <p className={`map-tip__text${n.status === "superseded" ? " is-struck" : ""}`}>{c?.statement ?? n.label}</p>
        {nextCard && (
          <p className="map-tip__next">
            <span>Now:</span> {nextCard.statement}
          </p>
        )}
        {truth && (
          <p className="map-tip__next">
            <span>Truth:</span> {truth.statement}
          </p>
        )}
        <p className="map-tip__meta">
          {where + (n.at ? ` · ${fmtDate(n.at)}` : "")}
          {c ? ` · ${c.citations} ${c.citations === 1 ? "quote" : "quotes"}` : ""}
        </p>
        <p className="map-tip__hint">{w.aeo && !n.truth ? "Click for the answer it came from and its history" : "Click to see its history and evidence"}</p>
      </>
    );
  } else if (n.type === "project") {
    body = (
      <>
        <p className="map-tip__title">{n.synthetic ? w.personalHub : n.label}</p>
        <p className="map-tip__meta">
          {fmtInt(n.count)} {w.aeo ? (n.count === 1 ? "fact or claim" : "facts and claims") : n.count === 1 ? "memory" : "memories"}
          {n.synthetic ? ` ${w.personalHint}` : ""}
        </p>
        {!n.synthetic && <p className="map-tip__hint">Click to show only this {w.project}</p>}
      </>
    );
  } else {
    const a = sessionById.get(n.id);
    body = (
      <>
        <div className="map-tip__chips">
          <AppBadge app={n.app} label={a?.engine_label} />
          <span className="map-tip__meta">
            {w.aeo ? "Answer" : "Session"} · {fmtDate(n.at)}
          </span>
        </div>
        <p className="map-tip__text">{n.label}</p>
      </>
    );
  }
  return (
    <div className="map-tip" style={{ left, top }} role="tooltip" data-id={n.id === PERSONAL_HUB ? undefined : n.id}>
      {body}
    </div>
  );
}

/* ---------------------------------------------------------------- legend */

type LegendItem = { key: string; label: string; hint: string; shape: ReactNode };

function Legend({
  items,
  counts,
  active,
  onToggle,
  onFocus,
  showSessions,
  sessionLabel,
}: {
  items: LegendItem[];
  counts: Record<string, number>;
  active: string[];
  onToggle: (k: string) => void;
  onFocus: (k: string | null) => void;
  showSessions: boolean;
  sessionLabel: string;
}) {
  return (
    <div className="legend" role="group" aria-label="Legend. Hover a group to highlight it, click to show only that group.">
      <ul className="legend__kinds">
        {items
          .filter((i) => (counts[i.key] ?? 0) > 0)
          .map((i) => {
            const on = active.length === 0 || active.includes(i.key);
            return (
              <li key={i.key}>
                <button
                  type="button"
                  className="legend__kind"
                  aria-pressed={active.includes(i.key)}
                  data-off={!on || undefined}
                  title={`${i.hint}. Click to show only these.`}
                  onClick={() => onToggle(i.key)}
                  onPointerEnter={() => onFocus(i.key)}
                  onPointerLeave={() => onFocus(null)}
                  onFocus={() => onFocus(i.key)}
                  onBlur={() => onFocus(null)}
                >
                  <span className="legend__shape">{i.shape}</span>
                  <span className="legend__name">{i.label}</span>
                  <span className="legend__num">{counts[i.key] ?? 0}</span>
                </button>
              </li>
            );
          })}
      </ul>
      <ul className="legend__keys">
        <li>
          <svg width="26" height="10" aria-hidden="true">
            <line x1="1" y1="5" x2="19" y2="5" className="legend-replaced" />
            <path d="M18 1.8 25 5 18 8.2Z" className="legend-arrow" />
          </svg>
          Replaced by
        </li>
        <li>
          <svg width="14" height="12" aria-hidden="true">
            <circle cx="7" cy="6" r="4.5" className="legend-faded" />
          </svg>
          Old version
        </li>
        {showSessions && (
          <li>
            <svg width="12" height="12" aria-hidden="true">
              <rect x="2" y="2" width="8" height="8" rx="1.6" className="legend-session" />
            </svg>
            {sessionLabel}
          </li>
        )}

      </ul>
    </div>
  );
}

function ActionShape() {
  return (
    <svg width="16" height="12" viewBox="0 0 16 12" aria-hidden="true">
      <rect x="1" y="1.5" width="14" height="9" rx="2" className="legend-action" />
    </svg>
  );
}

function LegendShape({ kind }: { kind: Kind }) {
  const fill = kindVar(kind);
  return (
    <svg width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true">
      {kind === "constraint" ? (
        <rect x={-3.6} y={-3.6} width={7.2} height={7.2} rx={1} transform="rotate(45)" style={{ fill }} />
      ) : kind === "decision" ? (
        <rect x={-4.3} y={-4.3} width={8.6} height={8.6} rx={2.2} style={{ fill }} />
      ) : (
        <circle r={4.6} style={{ fill }} />
      )}
    </svg>
  );
}

/* ---------------------------------------------------------------- popover */

function Popover({ children, onClose, id }: { children: ReactNode; onClose: () => void; id: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onDown = (e: PointerEvent) => {
      const wrap = ref.current?.parentElement;
      if (wrap && !wrap.contains(e.target as Node)) onClose();
    };
    // Escape is handled on the popover itself: inside the host, keydown never travels past the embed
    document.addEventListener("pointerdown", onDown);
    return () => {
      document.removeEventListener("pointerdown", onDown);
    };
  }, [onClose]);
  return (
    <div
      className="popover"
      ref={ref}
      id={id}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          e.stopPropagation();
          onClose();
        }
      }}
    >
      {children}
    </div>
  );
}

/* ---------------------------------------------------------------- list view */

function MemoryTable({
  cards,
  loading,
  error,
  kinds,
  legendOf,
  engineOk,
  showReplaced,
  showActive,
  query,
  projectNames,
  selectedId,
  onSelect,
}: {
  cards: MemoryCard[];
  loading: boolean;
  error: Error | null;
  kinds: Set<string> | null;
  legendOf: (c: MemoryCard) => string;
  engineOk: (c: MemoryCard) => boolean;
  showReplaced: boolean;
  showActive: boolean;
  query: string;
  projectNames: Record<string, string>;
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const w = useWords();
  const q = query.trim().toLowerCase();
  const rows = cards.filter(
    (c) =>
      (!kinds || kinds.has(legendOf(c))) &&
      engineOk(c) &&
      (showReplaced || c.status !== "superseded") &&
      (showActive || c.status !== "active") &&
      (!q || c.statement.toLowerCase().includes(q)),
  );
  if (error && !cards.length)
    return (
      <div className="list-wrap">
        <ErrorNote error={error} />
      </div>
    );
  if (loading)
    return (
      <div className="list-wrap">
        <ThinkingLoader phases={[w.aeo ? "Loading facts and claims" : "Loading memories"]} size="sm" />
      </div>
    );
  return (
    <div className="list-wrap">
      <table className="mem-table">
        <caption className="sr-only">{w.aeo ? "Facts and claims, newest first" : "Memories, newest first"}</caption>
        <thead>
          <tr>
            <th scope="col">{w.aeo ? "Verdict" : "Kind"}</th>
            <th scope="col">{w.aeo ? "Fact or claim" : "Memory"}</th>
            {w.aeo && <th scope="col">Engine</th>}
            <th scope="col">{w.aeo ? "Campaign" : "Applies to"}</th>
            <th scope="col">Status</th>
            <th scope="col">Since</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((c) => (
            <tr key={c.memory_id} data-selected={c.memory_id === selectedId || undefined} onClick={() => onSelect(c.memory_id)}>
              <td>
                {w.aeo ? (
                  c.action ? (
                    <Badge tone="info">Action</Badge>
                  ) : isTruthCard(c) ? (
                    <TruthBadge />
                  ) : (
                    <VerdictBadge verdict={c.verdict} />
                  )
                ) : (
                  <KindChip kind={c.kind} />
                )}
              </td>
              <td className="mem-table__statement">
                <button
                  type="button"
                  className={`link-btn link-btn--plain${c.status === "superseded" ? " is-struck" : ""}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelect(c.memory_id);
                  }}
                >
                  {c.statement}
                </button>
              </td>
              {w.aeo && <td>{isClaimCard(c) ? <AppBadge app={c.app} label={c.speaker} /> : <span className="muted">{c.action ? "Host app" : "—"}</span>}</td>}
              <td>
                <span className="tags">
                  {c.project_ids.length === 0 ? (
                    <ProjectTag id={null} none={w.everywhere} />
                  ) : (
                    c.project_ids.map((p) => <ProjectTag key={p} id={p} name={projectNames[p]} />)
                  )}
                </span>
              </td>
              <td>
                <StatusBadge status={c.status} />
              </td>
              <td className="mem-table__date">{fmtDate(c.valid_from)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length === 0 && <p className="muted list-empty">Nothing matches these filters.</p>}
    </div>
  );
}
