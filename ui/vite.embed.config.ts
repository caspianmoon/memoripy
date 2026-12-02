import react from "@vitejs/plugin-react";
import type { AtRule, PluginCreator, Rule } from "postcss";
import { defineConfig } from "vite";

const SCOPE = ".mp-embed";

/**
 * Scopes every rule of the app's stylesheets under .mp-embed, so nothing reaches the host's page:
 * `:root`, `html`, `body` and `#root` become the .mp-embed root itself, everything else becomes a descendant.
 * Keyframe steps are left alone (their names are prefixed with mp- in the source).
 */
const scopeCss: PluginCreator<void> = () => ({
  postcssPlugin: "memoripy-scope",
  Rule(rule: Rule) {
    const parent = rule.parent;
    if (parent?.type === "atrule" && /keyframes$/i.test((parent as AtRule).name)) return;
    rule.selectors = rule.selectors.map((raw) => {
      const sel = raw.trim();
      if (sel.startsWith(SCOPE)) return sel;
      const top = sel.match(/^(:root|html|body|#root)(?![\w-])/);
      if (top) return `${SCOPE}${sel.slice(top[0].length)}`;
      return `${SCOPE} ${sel}`;
    });
  },
});
scopeCss.postcss = true;

// `npm run build:embed` → dist-embed/memoripy-aeo.js: one ES module, React bundled, CSS injected by the module.
export default defineConfig({
  plugins: [react()],
  publicDir: false,
  define: {
    __MEMORIPY_EMBED__: "true",
    "process.env.NODE_ENV": JSON.stringify("production"),
  },
  css: { postcss: { plugins: [scopeCss()] } },
  build: {
    outDir: "dist-embed",
    emptyOutDir: true,
    target: "es2022",
    sourcemap: false,
    // library builds skip whitespace minification by default; the host loads this file as is
    minify: true,
    cssCodeSplit: false,
    lib: {
      entry: "src/embed.tsx",
      formats: ["es"],
      fileName: () => "memoripy-aeo.js",
    },
    rolldownOptions: {
      // one file; and Vite keeps whitespace in ES libraries, so let Rolldown minify the output itself
      output: { codeSplitting: false, minify: true },
    },
  },
});
