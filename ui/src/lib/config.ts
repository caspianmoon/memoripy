import { createContext, useContext } from "react";

/**
 * How this copy of the UI runs.
 * - agent: the local `memoripy ui` app (Claude Code and Codex memory)
 * - aeo:   AEO campaigns inside the host (campaigns, answers, engines)
 * `embed` is true when the host mounts the bundle into its own page.
 */
export type Mode = "agent" | "aeo";

export type AppConfig = {
  mode: Mode;
  embed: boolean;
  brand: { name: string; domain: string } | null;
  /** false for viewers: no create/edit/delete/correct/forget/review/ingest */
  canEdit: boolean;
  /** only owners may start "Read new answers" (it spends model requests) */
  isOwner: boolean;
};

let current: AppConfig = { mode: "agent", embed: false, brand: null, canEdit: true, isOwner: true };

export function setConfig(next: Partial<AppConfig>) {
  current = { ...current, ...next };
}
export const getConfig = () => current;
export const isAeo = () => current.mode === "aeo";

export const ConfigContext = createContext<AppConfig>(current);
export const useConfig = () => useContext(ConfigContext);
