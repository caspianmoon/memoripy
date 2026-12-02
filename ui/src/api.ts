// API client.
//
// Local app (`memoripy ui`, docs/agents-ui-api.md): the server prints a URL with `?token=…`. We read it once,
// keep it in sessionStorage, strip it from the address bar, and send it as `X-Memoripy-Token` on every request.
// `?mock=1` serves agent-memory mock data, `?mock=aeo` AEO mock data, `&scale=400` grows the agent mock.
//
// Embed inside the host (docs/aeo-embed.md): the host injects `request(path, { method, body })` and maps the relative
// path to its own endpoint. No token, no mock.

import { getConfig, setConfig } from "./lib/config";
import type {
  ActionDetail,
  ActionList,
  ValueReport,
  Campaign,
  CampaignInput,
  CampaignList,
  Graph,
  Health,
  IngestJob,
  IngestRequest,
  MemoryDetail,
  MemoryList,
  MutationResult,
  Overview,
  RecallResult,
  ReviewList,
  SessionList,
} from "./types";

const TOKEN_KEY = "memoripy.token";
const MOCK_KEY = "memoripy.mock";

type Method = "GET" | "POST" | "PATCH" | "DELETE";
/** path is relative, e.g. "overview" or "graph?campaign=c1" */
type Transport = (method: Method, path: string, body: unknown, signal?: AbortSignal) => Promise<unknown>;
export type EmbedRequest = (path: string, init: { method: Method; body?: unknown }) => Promise<unknown>;

let token: string | null = null;
let mockMode: "" | "agent" | "aeo" = "";
let mockScale = 0;
let transport: Transport = localTransport;

function safeSession(): Storage | null {
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

/** Local app: call once at start-up, before the first request. */
export function initApi(): void {
  const url = new URL(window.location.href);
  const store = safeSession();

  const fromUrl = url.searchParams.get("token");
  if (fromUrl) {
    token = fromUrl;
    try {
      store?.setItem(TOKEN_KEY, fromUrl);
    } catch {
      /* private mode: keep it in memory only */
    }
    url.searchParams.delete("token");
    window.history.replaceState(window.history.state, "", url.pathname + url.search + url.hash);
  } else {
    try {
      token = store?.getItem(TOKEN_KEY) ?? null;
    } catch {
      token = null;
    }
  }

  const mockParam = url.searchParams.get("mock");
  const parse = (v: string | null): typeof mockMode => (!v || v === "0" || v === "false" ? "" : v === "aeo" ? "aeo" : "agent");
  if (fromUrl && mockParam === null) {
    // A fresh link from `memoripy ui` always means the real backend
    mockMode = "";
    try {
      store?.removeItem(MOCK_KEY);
    } catch {
      /* ignore */
    }
  } else if (mockParam !== null) {
    mockMode = parse(mockParam);
    try {
      if (mockMode) store?.setItem(MOCK_KEY, mockMode);
      else store?.removeItem(MOCK_KEY);
    } catch {
      /* ignore */
    }
  } else {
    try {
      mockMode = parse(store?.getItem(MOCK_KEY) ?? null);
    } catch {
      mockMode = "";
    }
  }
  const scale = Number(url.searchParams.get("scale") ?? "0");
  mockScale = Number.isFinite(scale) ? Math.max(0, Math.min(2000, Math.floor(scale))) : 0;
  if (mockMode === "aeo") {
    const viewer = url.searchParams.get("role") === "viewer";
    setConfig({ mode: "aeo", brand: { name: "Acme", domain: "acme.example" }, canEdit: !viewer, isOwner: !viewer });
  }
}

/** Embed: use the host's request function for everything. */
export function setEmbedRequest(request: EmbedRequest) {
  transport = async (method, path, body) => {
    try {
      return await request(path, body === undefined ? { method } : { method, body });
    } catch (err) {
      const e = err as Error & { status?: number };
      throw new ApiError(typeof e.status === "number" ? e.status : statusFrom(e.message), e.message || "Request failed");
    }
  };
}

/** the host's request throws Error(message) without a status; recognise the common cases by their words. */
function statusFrom(message: string | undefined): number {
  if (!message) return 500;
  if (/\b409\b|stale|revision|conflict|changed since/i.test(message)) return 409;
  if (/\b404\b|not found/i.test(message)) return 404;
  if (/\b403\b|forbidden|not allowed/i.test(message)) return 403;
  return 500;
}

export const isMock = () => mockMode !== "";
export const hasToken = () => Boolean(token);

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** Fired when the server answers 401, so the shell can explain how to get a fresh link. */
export const UNAUTHORIZED_EVENT = "memoripy:unauthorized";

async function localTransport(method: Method, path: string, body: unknown, signal?: AbortSignal): Promise<unknown> {
  if (!__MEMORIPY_EMBED__ && mockMode === "aeo") {
    const { aeoMockRequest } = await import("./mock-aeo");
    try {
      return await aeoMockRequest(path, body === undefined ? { method } : { method, body }, signal);
    } catch (err) {
      const e = err as Error & { status?: number };
      if (e.name === "AbortError") throw e;
      throw new ApiError(e.status ?? statusFrom(e.message), e.message);
    }
  }
  if (!__MEMORIPY_EMBED__ && mockMode === "agent") {
    const { mockRequest } = await import("./mock");
    return mockRequest(method === "GET" ? "GET" : "POST", `/api/${path}`, body, { scale: mockScale, signal });
  }
  const headers: Record<string, string> = { Accept: "application/json" };
  if (token) headers["X-Memoripy-Token"] = token;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(`/api/${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
      credentials: "same-origin",
      cache: "no-store",
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError(0, "Can't reach the Memoripy server. Is `memoripy ui` still running?");
  }
  if (res.status === 401) {
    window.dispatchEvent(new Event(UNAUTHORIZED_EVENT));
    throw new ApiError(401, "This page needs the link that `memoripy ui` printed.");
  }
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!res.ok) {
    const msg =
      (data && typeof data === "object" && "error" in data && typeof (data as { error: unknown }).error === "string"
        ? (data as { error: string }).error
        : null) ?? `Request failed (${res.status})`;
    throw new ApiError(res.status, msg);
  }
  return data;
}

function request<T>(method: Method, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  return transport(method, path, body, signal) as Promise<T>;
}

function qs(params: Record<string, string | number | null | undefined>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "") continue;
    p.set(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : "";
}

/** The scope parameter: `project=` in agent memory, `campaign=` in AEO. */
const scope = (id: string | null | undefined) => ({ [getConfig().mode === "aeo" ? "campaign" : "project"]: id });

/**
 * Graph node ids are opaque and may carry a type prefix ("p:shop", "m:mem_…", "s:codex:…").
 * The rest of the API speaks in project ids and memory ids, so map nodes onto those:
 * project nodes → their project_id, memory nodes → the id without an "m:" prefix.
 */
export function normalizeGraph(g: Graph): Graph {
  const map = new Map<string, string>();
  for (const n of g.nodes) {
    let id = n.id;
    if (n.type === "project" && n.project_id) id = n.project_id;
    else if (n.type === "memory" && n.id.startsWith("m:")) id = n.id.slice(2);
    map.set(n.id, id);
  }
  return {
    nodes: g.nodes.map((n) => ({ ...n, id: map.get(n.id) ?? n.id })),
    edges: g.edges.map((e) => ({ ...e, source: map.get(e.source) ?? e.source, target: map.get(e.target) ?? e.target })),
  };
}

/** Path-segment encoding that keeps ":" and "@" readable (both are legal in a path segment, and ids look like "m:mem_…"). */
const enc = (id: string) => encodeURIComponent(id).replace(/%3A/gi, ":").replace(/%40/g, "@");

export const api = {
  health: (signal?: AbortSignal) => request<Health>("GET", "health", undefined, signal),
  overview: (signal?: AbortSignal) => request<Overview>("GET", "overview", undefined, signal),
  memories: (
    params: { project?: string | null; kind?: string | null; status?: string | null; q?: string | null; limit?: number },
    signal?: AbortSignal,
  ) => {
    const { project, ...rest } = params;
    return request<MemoryList>("GET", `memories${qs({ ...scope(project), ...rest })}`, undefined, signal);
  },
  memory: (id: string, signal?: AbortSignal) => request<MemoryDetail>("GET", `memories/${enc(id)}`, undefined, signal),
  correct: (id: string, statement: string) => request<MutationResult>("POST", `memories/${enc(id)}/correct`, { statement }),
  forget: (id: string) => request<MutationResult>("POST", `memories/${enc(id)}/forget`, {}),
  graph: (project: string | null, signal?: AbortSignal) =>
    request<Graph>("GET", `graph${qs(scope(project))}`, undefined, signal).then(normalizeGraph),
  recall: (q: string, project: string | null, signal?: AbortSignal) =>
    request<RecallResult>("GET", `recall${qs({ q, ...scope(project) })}`, undefined, signal),
  sessions: (project: string | null, signal?: AbortSignal) =>
    request<SessionList>("GET", `sessions${qs(scope(project))}`, undefined, signal),
  review: (signal?: AbortSignal) => request<ReviewList>("GET", "review", undefined, signal),
  decide: (id: string, action: "approve" | "dismiss") =>
    request<{ ok: boolean; error?: string }>("POST", `review/${enc(id)}`, { action }),
  ingest: (body: IngestRequest) => request<{ job_id: string }>("POST", "ingest", body),
  ingestJob: (jobId: string, signal?: AbortSignal) => request<IngestJob>("GET", `ingest/${enc(jobId)}`, undefined, signal),
  // AEO campaigns
  campaigns: (signal?: AbortSignal) => request<CampaignList>("GET", "campaigns", undefined, signal),
  createCampaign: (input: CampaignInput) => request<{ campaign: Campaign }>("POST", "campaigns", input),
  updateCampaign: (id: string, input: CampaignInput) => request<{ campaign: Campaign }>("PATCH", `campaigns/${enc(id)}`, input),
  deleteCampaign: (id: string) => request<{ removed: boolean }>("DELETE", `campaigns/${enc(id)}`),
  // AEO console
  actions: (params: { project?: string | null; status?: string | null }, signal?: AbortSignal) =>
    request<ActionList>("GET", `actions${qs({ ...scope(params.project), status: params.status })}`, undefined, signal),
  // action ids contain ":" and "/": always fully encoded (docs/aeo-embed.md)
  action: (id: string, signal?: AbortSignal) => request<ActionDetail>("GET", `actions/${encodeURIComponent(id)}`, undefined, signal),
  markLive: (id: string, body: { url: string; date: string }) =>
    request<{ ok?: boolean }>("POST", `actions/${encodeURIComponent(id)}/live`, body),
  /** recomputes actions, impact and value; the job is polled like an ingest job (ingest/<job_id>) */
  refresh: () => request<{ job_id: string }>("POST", "refresh", {}),
  value: (project: string | null, signal?: AbortSignal) => request<ValueReport>("GET", `value${qs(scope(project))}`, undefined, signal),
};
