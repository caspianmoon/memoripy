// Memoripy inside the host: the AEO campaigns embed (docs/aeo-embed.md).
//
//   const { mount } = await import('/aeo-memory/memoripy-aeo.js')
//   const unmount = mount(element, { mode: 'aeo', theme, brand, canEdit, isOwner, request })
//
// One ES module with React bundled in. Its CSS is injected once into <head> as <style data-memoripy-aeo>,
// every selector scoped under .mp-embed (vite.embed.config.ts rewrites the stylesheet at build time).
// Routing lives in memory, so the host keeps the address bar; the theme lives on the .mp-embed root.

import { StrictMode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { App } from "./App";
import { setEmbedRequest, type EmbedRequest } from "./api";
import { setConfig } from "./lib/config";
import { initRouter } from "./lib/router";
import { initTheme, type Theme } from "./lib/theme";
import appCss from "./styles.css?inline";
import embedCss from "./embed.css?inline";

export type MountOptions = {
  mode?: "aeo";
  /** start value; the embed has its own switch */
  theme?: Theme;
  brand?: { name: string; domain: string };
  /** false for viewers: no create/edit/delete/correct/forget/review/ingest (default false) */
  canEdit?: boolean;
  /** only owners may start "Read new answers" (default false) */
  isOwner?: boolean;
  /** the host's own fetch: relative path, adds cookies/CSRF, throws Error(message) on 4xx/5xx */
  request: EmbedRequest;
  /** first screen, e.g. "map" or "campaigns" (default "overview") */
  start?: string;
};

const STYLE_ATTR = "data-memoripy-aeo";
let styleUsers = 0;
let current: (() => void) | null = null;

function injectStyles(doc: Document) {
  styleUsers += 1;
  if (doc.head.querySelector(`style[${STYLE_ATTR}]`)) return;
  const el = doc.createElement("style");
  el.setAttribute(STYLE_ATTR, "");
  el.textContent = `${appCss}\n${embedCss}`;
  doc.head.appendChild(el);
}

function releaseStyles(doc: Document) {
  styleUsers = Math.max(0, styleUsers - 1);
  if (styleUsers === 0) doc.head.querySelector(`style[${STYLE_ATTR}]`)?.remove();
}

export function mount(element: HTMLElement, options: MountOptions): () => void {
  if (!element || typeof element.appendChild !== "function") throw new Error("memoripy-aeo: mount(element, options) needs a DOM element.");
  if (!options || typeof options.request !== "function") throw new Error("memoripy-aeo: options.request must be a function.");
  // One embed per page: the router, data cache and theme are module-wide
  current?.();

  setConfig({
    mode: "aeo",
    embed: true,
    brand: options.brand ?? null,
    canEdit: options.canEdit === true,
    isOwner: options.isOwner === true,
  });
  setEmbedRequest(options.request);
  initRouter("memory", options.start);

  const doc = element.ownerDocument;
  injectStyles(doc);
  const root = doc.createElement("div");
  root.className = "mp-embed";
  element.appendChild(root);
  initTheme({ target: root, initial: options.theme === "dark" ? "dark" : "light", persist: false });

  // Escape inside the embed (dialogs, panels, menus) never reaches the host's own handlers
  const stopEscape = (e: KeyboardEvent) => {
    if (e.key === "Escape") e.stopPropagation();
  };
  root.addEventListener("keydown", stopEscape);

  let reactRoot: Root | null = createRoot(root);
  reactRoot.render(
    <StrictMode>
      <App />
    </StrictMode>,
  );

  const unmount = () => {
    if (!reactRoot) return;
    reactRoot.unmount();
    reactRoot = null;
    root.removeEventListener("keydown", stopEscape);
    root.remove();
    releaseStyles(doc);
    if (current === unmount) current = null;
  };
  current = unmount;
  return unmount;
}

export default { mount };
