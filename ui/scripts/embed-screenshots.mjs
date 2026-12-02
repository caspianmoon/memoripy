// Screenshots of the embed inside embed-harness.html, both themes at 1440×900, plus leak checks.
//
//   npm run build:embed && npm run dev
//   node scripts/embed-screenshots.mjs http://127.0.0.1:5173/
//
// Uses a Playwright install outside this package (PLAYWRIGHT=/path/to/node_modules/playwright) and the installed Chrome.

import { mkdir } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.resolve(here, "../screenshots");
const base = (process.argv[2] ?? "http://127.0.0.1:5173/").replace(/\/?$/, "/");
const pwPath = process.env.PLAYWRIGHT ?? "playwright";
const { chromium } = await import(pathToFileURL(path.join(pwPath, "index.mjs")).href);

await mkdir(out, { recursive: true });
const browser = await chromium.launch({ channel: process.env.PW_CHANNEL ?? "chrome" });
const problems = [];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function open(theme, role = "owner") {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, colorScheme: theme });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => problems.push(`${theme}/${role} pageerror: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && problems.push(`${theme}/${role} console: ${m.text()}`));
  await page.route("**/*", (r) => (r.request().url().startsWith(base) ? r.continue() : (problems.push(`external request: ${r.request().url()}`), r.abort())));
  await page.goto(`${base}embed-harness.html?theme=${theme}&role=${role}`);
  await page.waitForLoadState("networkidle");
  await page.evaluate(() => {
    window.__hostEscapes = 0;
    document.addEventListener("keydown", (e) => e.key === "Escape" && (window.__hostEscapes += 1));
  });
  return { ctx, page };
}

const shot = async (page, name, theme, full = false) => {
  const file = path.join(out, `embed-${name}-${theme}-1440x900.png`);
  await page.screenshot({ path: file, fullPage: full });
  console.log("saved", path.relative(process.cwd(), file));
};
const tab = (page, name) => page.getByRole("tab", { name: new RegExp(`^${name}`) }).click();

for (const theme of ["light", "dark"]) {
  const { ctx, page } = await open(theme);
  await wait(2800);
  await shot(page, "01-overview", theme);
  await shot(page, "01-overview-full", theme, true);

  await tab(page, "Actions");
  await wait(2000);
  await page.locator(".action__chart .chart svg").hover({ position: { x: 420, y: 120 } }).catch(() => {});
  await wait(300);
  await shot(page, "02-actions", theme);
  await shot(page, "02-actions-full", theme, true);
  if (theme === "light") {
    await page.getByRole("button", { name: "Refresh progress" }).first().click();
    await wait(1600);
    await shot(page, "02-actions-refreshing", theme);
    await wait(2600);
  }
  await page.getByRole("button", { name: /Answer the r\/marketing thread/ }).click();
  await wait(1500);
  await shot(page, "02-actions-no-change", theme);

  await tab(page, "Value");
  await wait(2000);
  await shot(page, "03-value", theme);
  await shot(page, "03-value-full", theme, true);

  await tab(page, "Campaigns");
  await wait(1200);
  await shot(page, "04-campaigns", theme);
  await page.getByRole("button", { name: "Edit" }).click();
  await wait(700);
  await shot(page, "05-campaign-editor", theme);
  await page.keyboard.press("Escape");
  await wait(500);

  await tab(page, "Memory map");
  await wait(5600);
  await shot(page, "06-map", theme);
  await page.locator(".node--action[data-impact='up']").first().click({ force: true });
  await wait(1600);
  await shot(page, "06-map-action", theme);
  await page.keyboard.press("Escape");
  await wait(500);
  await page.getByRole("searchbox", { name: "Find a fact or claim" }).fill("$49");
  await wait(300);
  await page.keyboard.press("Enter");
  await wait(1500);
  for (let i = 0; i < 2; i++) {
    await page.locator(".replaced-by").click();
    await wait(1300);
  }
  await shot(page, "07-map-claim", theme);
  await page.locator(".truth-card").click();
  await wait(1500);
  await shot(page, "08-map-truth", theme);
  await page.keyboard.press("Escape");
  await wait(400);

  await tab(page, "Recall");
  await wait(600);
  await page.locator(".suggest__chip").first().click();
  await wait(2600);
  await shot(page, "09-recall", theme);

  await tab(page, "Answers");
  await wait(1200);
  await shot(page, "10-answers", theme);
  await page.getByRole("button", { name: "Read new answers" }).click();
  await wait(6200);
  await shot(page, "11-answers-read", theme);

  await tab(page, "Review");
  await wait(1200);
  await shot(page, "12-review", theme);

  const check = await page.evaluate(() => ({ ...window.__check(), hostEscapes: window.__hostEscapes }));
  console.log(`${theme} check:`, JSON.stringify(check));
  if (check.leaks.length) problems.push(`${theme}: host styles changed: ${check.leaks.join("; ")}`);
  if (check.unscoped.length) problems.push(`${theme}: unscoped selectors: ${check.unscoped.slice(0, 5).join(", ")}`);
  if (check.hashChanged || check.titleChanged) problems.push(`${theme}: embed touched the address bar or title`);
  if (check.hostEscapes) problems.push(`${theme}: ${check.hostEscapes} Escape key presses reached the host page`);
  await ctx.close();
}

// A viewer: no edits, no review answers, no reading new answers, no refresh, no mark-as-live
{
  const { ctx, page } = await open("light", "viewer");
  await wait(2400);
  for (const [name, file] of [
    ["Actions", "13-viewer-actions"],
    ["Campaigns", "14-viewer-campaigns"],
    ["Review", "15-viewer-review"],
    ["Answers", "16-viewer-answers"],
  ]) {
    await tab(page, name);
    await wait(1400);
    await shot(page, file, "light");
    const edit = await page
      .getByRole("button", { name: /^(Edit|Delete|New campaign|Read new answers|Approve|Dismiss|Refresh progress|Mark as live|Change live date)$/ })
      .count();
    if (edit) problems.push(`viewer sees ${edit} edit controls on ${name}`);
  }
  await ctx.close();
}

await browser.close();
if (problems.length) {
  console.log("\nProblems:");
  for (const p of [...new Set(problems)]) console.log(" -", p);
  process.exitCode = 1;
} else console.log("\nNo leaks, no page errors.");
