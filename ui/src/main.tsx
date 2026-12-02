import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { initApi } from "./api";
import { initTheme } from "./lib/theme";
import { initRouter } from "./lib/router";
import { App } from "./App";
import "./styles.css";

initTheme();
initApi();
initRouter("hash");

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
