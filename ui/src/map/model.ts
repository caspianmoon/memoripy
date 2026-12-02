import type { SimulationLinkDatum, SimulationNodeDatum } from "d3-force";
import type { Graph, GraphEdge, GraphEdgeType, GraphNode, ImpactVerdict, Kind, MemoryAction, Verdict } from "../types";

export const PERSONAL_HUB = "__personal__";

export type SimNode = SimulationNodeDatum & {
  id: string;
  /** "action": AEO only, added on the client from GET actions */
  type: GraphNode["type"] | "action";
  label: string;
  kind?: Kind;
  status?: GraphNode["status"];
  app?: GraphNode["app"];
  projectId: string | null;
  weight: number;
  at: string | null;
  r: number;
  /** Hubs this node is pulled toward (live objects, so dragging a hub moves its cluster). */
  anchors: SimNode[];
  /** Memories in this hub (hubs only) */
  count: number;
  /** Preferred distance from its hub (memories), so clusters spread into an even disc */
  orbit: number;
  /** What the legend groups by: the kind (agent memory) or truth/current/outdated/wrong/none (AEO) */
  legend: string;
  // AEO
  truth?: boolean;
  verdict?: Verdict | null;
  engine?: string | null;
  messageId?: string | null;
  /** an engine claim pulled toward the truth it was compared with */
  follows?: boolean;
  // AEO actions (memories whose card carries `action`)
  actionId?: string;
  impact?: ImpactVerdict | null;
  badge?: string;
  /** engine labels the action was measured on, to link it to those engines' claims */
  actionEngines?: string[];
  synthetic?: boolean;
};

export type SimLink = SimulationLinkDatum<SimNode> & {
  id: string;
  /** client-side: "compares" (an engine claim → its truth), "targets" (an action → the claims it aims at) */
  type: GraphEdgeType | "compares" | "targets";
  source: SimNode;
  target: SimNode;
};

export type Model = {
  nodes: SimNode[];
  links: SimLink[];
  hubs: SimNode[];
  byId: Map<string, SimNode>;
  /** neighbours per node id, for highlighting */
  adjacency: Map<string, Set<string>>;
  /** old id → new id */
  replacedBy: Map<string, string>;
  /** new id → old ids */
  replaces: Map<string, string[]>;
  /** rough radius of each hub's cluster, for the first camera fit */
  clusterRadius: Map<string, number>;
  /** the synthetic hub for memories that apply everywhere, if any */
  personal: SimNode | null;
  /** bridge memories (in several projects) stay at least this far from the personal hub */
  bridgeMin: number;
};

export type Filters = {
  /** legend keys to keep (kinds, or truth/verdicts in AEO); null = all */
  kinds: Set<string> | null;
  showReplaced: boolean;
  showSessions: boolean;
  /** AEO: engine labels to keep (truth is always kept); null = all */
  engines?: Set<string> | null;
};

/** AEO facts about a memory node, joined from /memories when the graph doesn't carry them. */
export type NodeFacts = {
  truth: boolean;
  verdict: Verdict | null;
  engine: string | null;
  messageId: string | null;
  label?: string | null;
  /** set when the memory is a host action */
  action?: MemoryAction | null;
};

/** The best outcome of an action, shown on its node: "+12", "…" (too early), "0", "?" */
export function actionBadge(outcomes: MemoryAction["outcomes"]): { impact: ImpactVerdict | null; badge: string } {
  const up = outcomes.filter((o) => o.verdict === "up" && o.delta).sort((a, b) => b.delta!.value - a.delta!.value)[0];
  if (up) return { impact: "up", badge: `+${Math.round(up.delta!.value)}` };
  const down = outcomes.find((o) => o.verdict === "down");
  if (down) return { impact: "down", badge: down.delta ? `${Math.round(down.delta.value)}` : "−" };
  if (outcomes.some((o) => o.verdict === "too_early")) return { impact: "too_early", badge: "…" };
  if (outcomes.some((o) => o.verdict === "no_change")) return { impact: "no_change", badge: "0" };
  if (outcomes.length) return { impact: "not_enough", badge: "?" };
  return { impact: null, badge: "·" };
}

export type BuildOptions = {
  aeo?: boolean;
  personalLabel?: string;
  facts?: (id: string, node: GraphNode) => NodeFacts | null;
};

export const memoryRadius = (weight: number) => 3.8 + Math.max(1, Math.min(10, weight)) * 0.62;
export const hubRadius = (count: number) => Math.min(36, 17 + Math.sqrt(count) * 2.3);
/** How far a hub's cluster reaches: the hub, a clear ring for its label, then the memories. */
const clusterSpread = (count: number) => 14 + Math.sqrt(Math.max(1, count)) * 10.5;
const HUB_GAP = 44;

/** Stable 0..1 from an id, so a memory keeps its place in its cluster between loads. */
function unit(id: string) {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) h = Math.imul(h ^ id.charCodeAt(i), 16777619);
  return ((h >>> 0) % 10000) / 10000;
}

/**
 * Build the simulation model from the API graph and the client-side filters.
 * Positions come from `cache` when a node was on screen before, so filtering never makes the map jump.
 */
export function buildModel(
  graph: Graph,
  filters: Filters,
  cache: Map<string, { x: number; y: number }>,
  projectNames: Record<string, string>,
  options: BuildOptions = {},
): Model {
  const aeo = !!options.aeo;
  const byId = new Map<string, SimNode>();
  const hubs: SimNode[] = [];

  // 1. Hubs (projects). Personal memories get a synthetic hub in the middle.
  for (const n of graph.nodes) {
    if (n.type !== "project") continue;
    const node: SimNode = {
      id: n.id,
      type: "project",
      label: projectNames[n.id] ?? n.label,
      projectId: n.id,
      weight: n.weight,
      at: n.at ?? null,
      r: 20,
      anchors: [],
      count: 0,
      orbit: 0,
      legend: "hub",
    };
    byId.set(n.id, node);
    hubs.push(node);
  }

  // Which projects each memory belongs to (edge direction is not assumed)
  const memberOf = new Map<string, string[]>();
  for (const e of graph.edges) {
    if (e.type !== "in_project") continue;
    const [mem, proj] = byId.get(e.source)?.type === "project" ? [e.target, e.source] : [e.source, e.target];
    if (!memberOf.has(mem)) memberOf.set(mem, []);
    memberOf.get(mem)!.push(proj);
  }

  // 2. Memories
  const memories: SimNode[] = [];
  for (const n of graph.nodes) {
    if (n.type !== "memory") continue;
    const facts: NodeFacts | null = aeo
      ? (options.facts?.(n.id, n) ?? {
          truth: !n.action && (n.source_class === "owner_configuration" || (!n.speaker && n.source_class !== "external_content")),
          verdict: n.verdict ?? null,
          engine: n.speaker ?? null,
          messageId: null,
          action: n.action ?? null,
        })
      : null;
    const isAction = !!facts?.action;
    const legend = facts ? (isAction ? "action" : facts.truth ? "truth" : (facts.verdict ?? "none")) : (n.kind ?? "other");
    if (filters.kinds && !filters.kinds.has(legend)) continue;
    if (facts && !facts.truth && !isAction && filters.engines && !filters.engines.has(facts.engine ?? "")) continue;
    if (!filters.showReplaced && n.status === "superseded") continue;
    const node: SimNode = {
      id: n.id,
      type: "memory",
      label: (facts?.truth && facts.label) || n.label,
      kind: n.kind ?? "other",
      status: n.status ?? "active",
      projectId: n.project_id ?? null,
      weight: n.weight,
      at: n.at ?? null,
      r: isAction ? 13 : facts?.truth ? memoryRadius(n.weight) + 2.5 : memoryRadius(n.weight),
      anchors: [],
      count: 0,
      orbit: 0,
      legend,
      truth: facts?.truth,
      verdict: facts?.verdict ?? null,
      engine: facts?.engine ?? null,
      messageId: facts?.messageId ?? null,
      ...(isAction
        ? {
            actionId: facts!.action!.id,
            ...actionBadge(facts!.action!.outcomes),
            actionEngines: facts!.action!.outcomes.map((o) => o.engine_label),
            label: facts!.action!.title || n.label,
          }
        : {}),
    };
    byId.set(n.id, node);
    memories.push(node);
  }

  let personal: SimNode | null = null;
  for (const m of memories) {
    const projects = (memberOf.get(m.id) ?? (m.projectId ? [m.projectId] : [])).map((p) => byId.get(p)).filter((p): p is SimNode => !!p && p.type === "project");
    if (projects.length) {
      m.anchors = projects;
      projects.forEach((p) => (p.count += 1));
    } else {
      if (!personal) {
        personal = {
          id: PERSONAL_HUB,
          type: "project",
          label: options.personalLabel ?? "Personal",
          projectId: null,
          weight: 6,
          at: null,
          r: 20,
          anchors: [],
          count: 0,
          orbit: 0,
          legend: "hub",
          synthetic: true,
        };
        byId.set(PERSONAL_HUB, personal);
      }
      m.anchors = [personal];
      personal.count += 1;
    }
  }
  if (personal) hubs.unshift(personal);

  // 3. Sessions (optional): only those linked to a visible memory
  const sessions: SimNode[] = [];
  if (filters.showSessions) {
    for (const n of graph.nodes) {
      if (n.type !== "session") continue;
      const hub = n.project_id ? byId.get(n.project_id) : null;
      const node: SimNode = {
        id: n.id,
        type: "session",
        label: n.label,
        app: n.app,
        projectId: n.project_id ?? null,
        weight: n.weight,
        at: n.at ?? null,
        r: 4.6,
        anchors: hub && hub.type === "project" ? [hub] : personal ? [personal] : [],
        count: 0,
        orbit: 0,
        legend: "session",
      };
      byId.set(n.id, node);
      sessions.push(node);
    }
  }

  // 4. Links
  const links: SimLink[] = [];
  const addLink = (e: GraphEdge, i: number, source: SimNode, target: SimNode) =>
    links.push({ id: `${e.type}:${source.id}:${target.id}:${i}`, type: e.type, source, target });
  const replacedBy = new Map<string, string>();
  const replaces = new Map<string, string[]>();
  graph.edges.forEach((e, i) => {
    let s = byId.get(e.source);
    let t = byId.get(e.target);
    if (!s || !t) return;
    if (e.type === "replaced_by") {
      // The old end is the superseded one; fall back to source → target.
      if (s.status === "active" && t.status === "superseded") [s, t] = [t, s];
      replacedBy.set(s.id, t.id);
      replaces.set(t.id, [...(replaces.get(t.id) ?? []), s.id]);
    }
    if (e.type === "from_session") {
      if (s.type === "session") [s, t] = [t, s]; // memory → session
      if (t.type !== "session") return;
    }
    if (e.type === "in_project") {
      if (s.type === "project") [s, t] = [t, s]; // memory → project
    }
    addLink(e, i, s, t);
  });
  for (const m of memories) {
    if (m.anchors[0] === personal && personal) addLink({ source: m.id, target: PERSONAL_HUB, type: "in_project" }, -1, m, personal);
  }
  // AEO: each engine claim leans toward the truth it was compared with (same campaign message)
  if (aeo) {
    const truthByMessage = new Map<string, SimNode>();
    for (const m of memories) if (m.truth && m.messageId && m.status !== "superseded") truthByMessage.set(m.messageId, m);
    // …and each action leans toward the claims of the engines it was measured on
    for (const a of memories) {
      if (!a.actionId || !a.actionEngines?.length) continue;
      const engines = new Set(a.actionEngines);
      const hub = a.anchors[0];
      let n = 0;
      for (const c of memories) {
        if (n >= 8) break;
        if (c.actionId || c.truth || c.status === "superseded" || c.anchors[0] !== hub || !engines.has(c.engine ?? "")) continue;
        links.push({ id: `targets:${a.id}:${c.id}`, type: "targets", source: a, target: c });
        n++;
      }
    }
    for (const m of memories) {
      if (m.truth || m.actionId || !m.messageId) continue;
      const t = truthByMessage.get(m.messageId);
      if (!t) continue;
      m.follows = true;
      links.push({ id: `compares:${m.id}:${t.id}`, type: "compares", source: m, target: t });
    }
  }

  // Drop sessions that ended up with no visible memory
  const linkedSessions = new Set(links.filter((l) => l.type === "from_session").map((l) => l.target.id));
  const keptSessions = sessions.filter((s) => linkedSessions.has(s.id));
  for (const s of sessions) if (!linkedSessions.has(s.id)) byId.delete(s.id);

  // Hub sizes, and each memory's preferred distance from its hub
  for (const h of hubs) h.r = hubRadius(h.count);
  for (const n of [...memories, ...keptSessions]) {
    const hub = n.anchors[0];
    if (!hub) continue;
    const spread = clusterSpread(hub.count);
    // heavier memories sit a little closer to their hub
    const pull = 1.08 - Math.min(10, n.weight) * 0.035;
    n.orbit = n.actionId
      ? hub.r + 30 + unit(n.id) * 16 // actions sit between the hub and the claims they aim at
      : n.truth
      ? hub.r + HUB_GAP + 26 + spread * (0.55 + unit(n.id) * 0.35) // the brand's facts ring the hub; each gathers its claims round it
      : hub.r + HUB_GAP + Math.sqrt(unit(n.id)) * spread * pull + (n.type === "session" ? spread * 0.35 : 0);
  }

  // 5. Anchor layout: personal in the middle, projects on a ring around it,
  //    ordered so projects that share memories sit next to each other.
  const clusterRadius = new Map<string, number>();
  for (const h of hubs) clusterRadius.set(h.id, h.r + HUB_GAP + clusterSpread(h.count) + 18);
  let ring = hubs.filter((h) => !h.synthetic);
  if (ring.length > 2 && ring.length <= 7) ring = bestRingOrder(ring, memories);
  const maxR = Math.max(60, ...ring.map((h) => clusterRadius.get(h.id)!));
  const personalR = personal ? clusterRadius.get(personal.id)! : 0;
  const k = ring.length;
  let R = 0;
  if (k === 1 && !personal) R = 0;
  else if (k >= 1) {
    const sep = k >= 2 ? (maxR * 2 + 40) / (2 * Math.sin(Math.PI / k)) : 0;
    R = Math.max(sep, personal ? personalR + maxR + 30 : 0, 200);
  }
  ring.forEach((h, i) => {
    const angle = -Math.PI / 2 + (i / Math.max(1, k)) * Math.PI * 2 + (k === 2 ? Math.PI / 2 : 0);
    const ax = R * Math.cos(angle) * 1.12; // a little wider than tall: screens are wide
    const ay = R * Math.sin(angle) * 0.86;
    const cached = cache.get(h.id);
    h.fx = cached?.x ?? ax;
    h.fy = cached?.y ?? ay;
    h.x = h.fx;
    h.y = h.fy;
  });
  if (personal) {
    const cached = cache.get(personal.id);
    personal.fx = cached?.x ?? 0;
    personal.fy = cached?.y ?? 0;
    personal.x = personal.fx;
    personal.y = personal.fy;
  }
  const bridgeMin = personal ? personalR + 24 : 0;

  // 6. Starting positions: cached, or a soft bloom around the cluster centre
  let seed = 7;
  const rnd = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  for (const n of [...memories, ...keptSessions]) {
    const cached = cache.get(n.id);
    if (cached) {
      n.x = cached.x;
      n.y = cached.y;
      continue;
    }
    const ax = n.anchors.length ? n.anchors.reduce((t, a) => t + (a.x ?? 0), 0) / n.anchors.length : 0;
    const ay = n.anchors.length ? n.anchors.reduce((t, a) => t + (a.y ?? 0), 0) / n.anchors.length : 0;
    // Start a little inside the final orbit, at a random angle: the cluster opens like a flower
    const a = rnd() * Math.PI * 2;
    const d = n.anchors.length > 1 ? 10 : (n.anchors[0]?.r ?? 0) + (n.orbit - (n.anchors[0]?.r ?? 0)) * 0.45;
    n.x = ax + Math.cos(a) * d;
    n.y = ay + Math.sin(a) * d;
  }

  const nodes = [...hubs, ...keptSessions, ...memories];

  // 7. Adjacency for highlighting (replacement chains count as one neighbourhood)
  const adjacency = new Map<string, Set<string>>();
  const link = (a: string, b: string) => {
    if (!adjacency.has(a)) adjacency.set(a, new Set());
    adjacency.get(a)!.add(b);
  };
  for (const l of links) {
    link(l.source.id, l.target.id);
    link(l.target.id, l.source.id);
  }

  return { nodes, links, hubs, byId, adjacency, replacedBy, replaces, clusterRadius, personal, bridgeMin };
}

/** Everything connected to `id`, plus whole replacement chains. Hubs of the node are included, other hubs' members are not. */
export function neighbourhood(model: Model, id: string): Set<string> {
  const out = new Set<string>([id]);
  const node = model.byId.get(id);
  if (!node) return out;
  if (node.type === "project") {
    for (const n of model.adjacency.get(id) ?? []) out.add(n);
    return out;
  }
  for (const n of model.adjacency.get(id) ?? []) out.add(n);
  // follow replacement chains both ways
  const seen = new Set<string>([id]);
  const stack = [id];
  while (stack.length) {
    const cur = stack.pop()!;
    const linked = [model.replacedBy.get(cur), ...(model.replaces.get(cur) ?? [])];
    for (const n of linked) {
      if (!n || seen.has(n)) continue;
      seen.add(n);
      out.add(n);
      stack.push(n);
    }
  }
  return out;
}

/** Order ring hubs so pairs that share memories are neighbours (exhaustive for up to 7 projects). */
function bestRingOrder(ring: SimNode[], memories: SimNode[]): SimNode[] {
  const idx = new Map(ring.map((h, i) => [h.id, i]));
  const shared: number[][] = ring.map(() => ring.map(() => 0));
  for (const m of memories) {
    const ids = m.anchors.map((a) => idx.get(a.id)).filter((i): i is number => i !== undefined);
    for (let a = 0; a < ids.length; a++)
      for (let b = a + 1; b < ids.length; b++) {
        shared[ids[a]][ids[b]] += 1;
        shared[ids[b]][ids[a]] += 1;
      }
  }
  const n = ring.length;
  let best = ring.map((_, i) => i);
  let bestScore = -1;
  const rest = best.slice(1);
  const permute = (arr: number[], l: number) => {
    if (l === arr.length) {
      const order = [0, ...arr];
      let score = 0;
      for (let i = 0; i < n; i++) score += shared[order[i]][order[(i + 1) % n]];
      if (score > bestScore) {
        bestScore = score;
        best = order;
      }
      return;
    }
    for (let i = l; i < arr.length; i++) {
      [arr[l], arr[i]] = [arr[i], arr[l]];
      permute(arr, l + 1);
      [arr[l], arr[i]] = [arr[i], arr[l]];
    }
  };
  permute(rest, 0);
  return best.map((i) => ring[i]);
}
