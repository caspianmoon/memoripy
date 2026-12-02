import { useSyncExternalStore } from "react";

export type Screen = "overview" | "actions" | "value" | "campaigns" | "map" | "recall" | "sessions" | "review";
export const SCREENS: Screen[] = ["overview", "actions", "value", "campaigns", "map", "recall", "sessions", "review"];

export type Route = { screen: Screen; params: URLSearchParams };

/**
 * Local app: the route lives in location.hash (#/map?memory=…), so links can be shared and reloaded.
 * Embed: the host owns the address bar, so the route lives in memory and nothing touches location.
 */
let kind: "hash" | "memory" = "hash";
let current: Route = { screen: "overview", params: new URLSearchParams() };
const subs = new Set<() => void>();
const emit = () => subs.forEach((s) => s());

function parse(raw: string): Route {
  const [path, query = ""] = raw.replace(/^#?\/?/, "").split("?");
  const screen = (SCREENS as string[]).includes(path) ? (path as Screen) : "overview";
  return { screen, params: new URLSearchParams(query) };
}

let listening = false;
export function initRouter(mode: "hash" | "memory", start?: string) {
  kind = mode;
  if (mode === "hash") {
    current = parse(window.location.hash);
    if (!listening) {
      listening = true;
      window.addEventListener("hashchange", () => {
        if (kind !== "hash") return;
        current = parse(window.location.hash);
        emit();
      });
    }
  } else {
    current = parse(start ?? "overview");
  }
  emit();
}

export const isMemoryRouting = () => kind === "memory";

export function useRoute(): Route {
  return useSyncExternalStore(
    (cb) => {
      subs.add(cb);
      return () => subs.delete(cb);
    },
    () => current,
  );
}

export function href(screen: Screen, params?: Record<string, string | null | undefined>) {
  const p = new URLSearchParams();
  if (params) for (const [k, v] of Object.entries(params)) if (v) p.set(k, v);
  const q = p.toString();
  return `#/${screen}${q ? `?${q}` : ""}`;
}

export function navigate(screen: Screen, params?: Record<string, string | null | undefined>, replace = false) {
  const h = href(screen, params);
  if (kind === "memory") {
    current = parse(h);
    emit();
    return;
  }
  if (replace) {
    window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${h}`);
    current = parse(h);
    emit();
  } else {
    window.location.hash = h;
  }
}
