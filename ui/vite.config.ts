import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run build` writes the app into the Python package, where `memoripy ui` serves it.
const outDir = fileURLToPath(new URL("../memoripy/agents/ui_static", import.meta.url));

export default defineConfig({
  // Relative asset paths, so the page works from any mount point the backend chooses.
  base: "./",
  plugins: [react()],
  define: { __MEMORIPY_EMBED__: "false" },
  build: {
    outDir,
    emptyOutDir: true,
    // Not "assets": the repo's .gitignore ignores every assets/ folder, which would drop the bundle from commits.
    assetsDir: "app",
    target: "es2022",
    sourcemap: false,
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      // Run `memoripy ui --port 8777` (or the backend's dev server) and the app talks to it.
      "/api": { target: "http://127.0.0.1:8777", changeOrigin: false },
    },
  },
  preview: { host: "127.0.0.1", port: 4173 },
});
