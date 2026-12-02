import { useConfig, type AppConfig } from "./config";

/** The product's words per mode: projects/sessions/apps in agent memory, campaigns/answers/engines in AEO. */
export function wordsFor(config: AppConfig) {
  const aeo = config.mode === "aeo";
  const brand = config.brand?.name ?? "your brand";
  return {
    aeo,
    brand,
    project: aeo ? "campaign" : "project",
    projects: aeo ? "campaigns" : "projects",
    Projects: aeo ? "Campaigns" : "Projects",
    allProjects: aeo ? "All campaigns" : "All projects",
    anyProject: aeo ? "Any campaign" : "Any project",
    session: aeo ? "answer" : "session",
    sessions: aeo ? "answers" : "sessions",
    Sessions: aeo ? "Answers" : "Sessions",
    app: aeo ? "engine" : "app",
    readNew: aeo ? "Read new answers" : "Read new sessions",
    personalHub: aeo ? "No campaign" : "Personal",
    personalHint: aeo ? "not part of any campaign" : "that apply in every project",
    everywhere: aeo ? "No campaign" : "Everywhere",
    recallPlaceholder: aeo ? `What does ChatGPT say about ${brand}'s pricing?` : "Ask your memory, e.g. what database does shop use?",
  };
}

export const useWords = () => wordsFor(useConfig());
