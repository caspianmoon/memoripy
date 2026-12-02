import type { Overview } from "../types";
import { APP_LABEL } from "./kinds";

/** "Claude Code · signed in", "Codex · ChatGPT sign-in" – the provider's own detail when it is short. */
export function providerText(p: Overview["provider"]) {
  if (!p || p.name === "none") return { label: "No model connected", tone: "neutral" as const };
  const name = APP_LABEL[p.name];
  const detail = p.detail && p.detail.length <= 28 ? p.detail : p.signed_in ? "signed in" : "not signed in";
  return { label: `${name} · ${detail}`, tone: p.signed_in ? ("success" as const) : ("warning" as const) };
}
