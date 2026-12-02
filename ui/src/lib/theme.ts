import { useSyncExternalStore } from "react";

export type Theme = "dark" | "light";
const KEY = "memoripy.theme";

/** Local app: the theme lives on <html>. Embed: on the .mp-embed root, never on the host's document. */
let target: HTMLElement | null = null;
let persist = true;
let theme: Theme = "dark";

export function initTheme(options?: { target?: HTMLElement; initial?: Theme; persist?: boolean }) {
  target = options?.target ?? document.documentElement;
  persist = options?.persist ?? true;
  let t: Theme = options?.initial ?? "dark";
  if (persist) {
    try {
      const q = new URLSearchParams(window.location.search).get("theme");
      const saved = window.localStorage.getItem(KEY);
      if (q === "light" || q === "dark") t = q;
      else if (saved === "light" || saved === "dark") t = saved;
    } catch {
      /* storage blocked: keep the default */
    }
  }
  apply(t);
}

function apply(t: Theme) {
  theme = t;
  const el = target ?? document.documentElement;
  el.classList.toggle("dark", t === "dark");
  el.setAttribute("data-theme", t);
  el.style.colorScheme = t;
}

const subs = new Set<() => void>();
export function setTheme(t: Theme) {
  apply(t);
  if (persist) {
    try {
      window.localStorage.setItem(KEY, t);
    } catch {
      /* ignore */
    }
  }
  subs.forEach((s) => s());
}

export function useTheme(): Theme {
  return useSyncExternalStore(
    (cb) => {
      subs.add(cb);
      return () => subs.delete(cb);
    },
    () => theme,
  );
}
