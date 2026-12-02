// Screenshots of every screen in both themes, against the mock data.
//
//   npm run dev                       # or: npx vite --port 5199
//   PLAYWRIGHT=/path/to/node_modules/playwright node scripts/screenshots.mjs http://127.0.0.1:5173/
//
// Playwright is not a dependency of this package; point PLAYWRIGHT at any install
// (it launches the installed Google Chrome, so no browser download is needed).

import { mkdir } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.resolve(here, "../screenshots");
const base = (process.argv[2] ?? "http://127.0.0.1:5173/").replace(/\/?$/, "/");
const only = process.argv[3] ?? "";
const pwPath = process.env.PLAYWRIGHT ?? "playwright";
const { chromium } = await import(pathToFileURL(path.join(pwPath, "index.mjs")).href);

await mkdir(out, { recursive: true });
const browser = await chromium.launch({ channel: process.env.PW_CHANNEL ?? "chrome" });
const errors = [];

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function shoot(theme, size, name, route, steps, { scale, fullPage = false } = {}) {
  if (only && !name.includes(only)) return;
  const ctx = await browser.newContext({ viewport: size, deviceScaleFactor: 2, colorScheme: theme, reducedMotion: "no-preference" });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => errors.push(`${name}/${theme}: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(`${name}/${theme}: ${m.text()}`);
  });
  // No external network: anything not on the dev server fails loudly
  await page.route("**/*", (r) => (r.request().url().startsWith(base) || r.request().url().startsWith("data:") ? r.continue() : (errors.push(`external request: ${r.request().url()}`), r.abort())));
  const q = new URLSearchParams({ mock: "1", theme });
  if (scale) q.set("scale", String(scale));
  await page.goto(`${base}?${q}#/${route}`);
  await page.waitForLoadState("networkidle");
  if (steps) await steps(page);
  const file = path.join(out, `${name}-${theme}-${size.width}x${size.height}.png`);
  await page.screenshot({ path: file, fullPage });
  console.log("saved", path.relative(process.cwd(), file));
  await ctx.close();
}

const big = { width: 1600, height: 1000 };
const std = { width: 1280, height: 800 };

for (const theme of ["dark", "light"]) {
  await shoot(theme, std, "01-overview", "overview", (p) => wait(2200));
  await shoot(theme, std, "01-overview-full", "overview", (p) => wait(2200), { fullPage: true });

  for (const size of [big, std]) {
    await shoot(theme, size, "02-map", "map", (p) => wait(4800));
  }
  await shoot(theme, std, "03-map-hover", "map", async (p) => {
    await wait(4800);
    const box = await p.locator(".node--memory.node--w-hi").nth(3).boundingBox();
    if (box) await p.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await wait(500);
  });
  await shoot(theme, std, "04-map-memory", "map", async (p) => {
    await wait(4200);
    await p.getByRole("searchbox", { name: "Find a memory" }).fill("Neon");
    await wait(300);
    await p.keyboard.press("Enter");
    await wait(2200);
  });
  await shoot(theme, std, "05-map-chain", "map", async (p) => {
    await wait(4200);
    await p.getByRole("searchbox", { name: "Find a memory" }).fill("qwen3.7");
    await wait(300);
    await p.keyboard.press("Enter");
    await wait(2200);
  });
  await shoot(theme, std, "06-map-correct-dialog", "map", async (p) => {
    await wait(3000);
    await p.getByRole("searchbox", { name: "Find a memory" }).fill("commit .env");
    await wait(300);
    await p.keyboard.press("Enter");
    await wait(1500);
    await p.getByRole("button", { name: "Correct" }).click();
    await wait(600);
  });
  await shoot(theme, std, "07-map-sessions", "map?sessions=1", (p) => wait(5000));
  await shoot(theme, std, "08-map-list", "map?view=list", (p) => wait(1200));
  await shoot(theme, big, "09-map-400", "map", (p) => wait(6500), { scale: 400 });
  await shoot(theme, std, "09-map-400", "map", (p) => wait(6500), { scale: 400 });
  await shoot(theme, std, "09-map-400-zoom", "map", async (p) => {
    await wait(6500);
    await p.mouse.move(640, 430);
    for (let i = 0; i < 6; i++) {
      await p.mouse.wheel(0, -120);
      await wait(60);
    }
    await wait(500);
  }, { scale: 400 });

  await shoot(theme, std, "10-recall", "recall?q=What%20database%20does%20shop%20use%20now%3F&project=shop", (p) => wait(2600));
  await shoot(theme, std, "10-recall-full", "recall?q=What%20database%20does%20shop%20use%20now%3F&project=shop", (p) => wait(2600), { fullPage: true });
  await shoot(theme, std, "11-recall-never", "recall?q=What%20must%20I%20never%20do%3F", (p) => wait(2600));
  await shoot(theme, std, "12-recall-abstain", "recall?q=What%20is%20my%20dog%20called%3F", (p) => wait(2600));

  await shoot(theme, std, "13-sessions", "sessions", (p) => wait(1200));
  await shoot(theme, std, "14-sessions-running", "sessions", async (p) => {
    await wait(800);
    await p.getByRole("button", { name: "Read new sessions" }).click();
    await wait(4200);
  });
  await shoot(theme, std, "15-sessions-done", "sessions", async (p) => {
    await wait(800);
    await p.getByRole("button", { name: "Read new sessions" }).click();
    await wait(10500);
  });

  await shoot(theme, std, "16-review", "review", (p) => wait(1200));
  await shoot(theme, std, "17-review-decided", "review", async (p) => {
    await wait(1000);
    await p.getByRole("button", { name: "Dismiss" }).first().click();
    await wait(1800);
  });
}

await browser.close();
if (errors.length) {
  console.log("\nPage errors:");
  for (const e of [...new Set(errors)]) console.log(" -", e);
  process.exitCode = 1;
}
