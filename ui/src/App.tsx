import { lazy, Suspense, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, isMock, UNAUTHORIZED_EVENT, ApiError } from "./api";
import { useDataVersion, useLoad } from "./lib/hooks";
import { navigate, useRoute, type Screen } from "./lib/router";
import { setTheme, useTheme } from "./lib/theme";
import { ConfigContext, getConfig, setConfig } from "./lib/config";
import { wordsFor } from "./lib/words";
import { IconCampaign, IconMap, IconMoon, IconOverview, IconRecall, IconReview, IconSessions, IconSpark, IconSun, IconToken, Logo } from "./icons";
import { SegmentedControl } from "./vendor/affectui/segmented-control-clean";
import { Badge } from "./vendor/affectui/badge-clean";
import { CodeBlock } from "./vendor/affectui/code-block-clean";
import { ToastProvider } from "./components/Toasts";
import { Link } from "./components/Link";
import { OverviewScreen } from "./screens/Overview";
import type { Overview } from "./types";
import { providerText } from "./lib/provider";

// Screens other than the overview load on first visit, so the first paint stays small.
const MapScreen = lazy(() => import("./screens/MapScreen").then((m) => ({ default: m.MapScreen })));
const RecallScreen = lazy(() => import("./screens/Recall").then((m) => ({ default: m.RecallScreen })));
const SessionsScreen = lazy(() => import("./screens/Sessions").then((m) => ({ default: m.SessionsScreen })));
const ReviewScreen = lazy(() => import("./screens/Review").then((m) => ({ default: m.ReviewScreen })));
const CampaignsScreen = lazy(() => import("./screens/Campaigns").then((m) => ({ default: m.CampaignsScreen })));
const ActionsScreen = lazy(() => import("./screens/Actions").then((m) => ({ default: m.ActionsScreen })));
const ValueScreen = lazy(() => import("./screens/Value").then((m) => ({ default: m.ValueScreen })));

type NavItem = { screen: Screen; label: string; icon: ReactNode };

function navFor(aeo: boolean): NavItem[] {
  const w = wordsFor({ ...getConfig(), mode: aeo ? "aeo" : "agent" });
  return [
    { screen: "overview", label: "Overview", icon: <IconOverview /> },
    ...(aeo
      ? [
          { screen: "actions" as Screen, label: "Actions", icon: <IconSpark /> },
          { screen: "value" as Screen, label: "Value", icon: <IconToken /> },
          { screen: "campaigns" as Screen, label: "Campaigns", icon: <IconCampaign /> },
        ]
      : []),
    { screen: "map", label: "Memory map", icon: <IconMap /> },
    { screen: "recall", label: "Recall", icon: <IconRecall /> },
    { screen: "sessions", label: w.Sessions, icon: <IconSessions /> },
    { screen: "review", label: "Review", icon: <IconReview /> },
  ];
}

export function App() {
  const route = useRoute();
  const version = useDataVersion();
  const overview = useLoad((s) => api.overview(s), `overview:${version}`);
  const [unauthorized, setUnauthorized] = useState(false);

  // The brand comes from the host's mount options, or from the overview
  const brand = getConfig().brand ?? overview.data?.brand ?? null;
  const mode = getConfig().mode === "aeo" || overview.data?.mode === "aeo" ? "aeo" : "agent";
  const config = useMemo(() => {
    setConfig({ mode, brand });
    return { ...getConfig() };
  }, [mode, brand]);
  const aeo = config.mode === "aeo";
  const nav = useMemo(() => navFor(aeo), [aeo]);
  const aeoOnly: Screen[] = ["campaigns", "actions", "value"];
  const screen: Screen = !aeo && aeoOnly.includes(route.screen) ? "overview" : route.screen;

  useEffect(() => {
    if (config.embed) return;
    const on = () => setUnauthorized(true);
    window.addEventListener(UNAUTHORIZED_EVENT, on);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, on);
  }, [config.embed]);

  useEffect(() => {
    // the host owns the page title inside the embed
    if (config.embed) return;
    const label = nav.find((n) => n.screen === screen)?.label ?? "Overview";
    document.title = `${label} · Memoripy`;
  }, [screen, nav, config.embed]);

  // In `npm run dev` the proxy answers 5xx when the backend isn't running
  const offline =
    !config.embed &&
    overview.error instanceof ApiError &&
    (overview.error.status === 0 || (import.meta.env.DEV && overview.error.status >= 500 && !overview.data));

  const projects = overview.data?.projects ?? [];
  const body = (
    <Suspense fallback={<div className="screen-loading" aria-busy="true" />}>
      {screen === "overview" && <OverviewScreen overview={overview} />}
      {screen === "campaigns" && <CampaignsScreen />}
      {screen === "actions" && <ActionsScreen params={route.params} projects={projects} />}
      {screen === "value" && <ValueScreen projects={projects} />}
      {screen === "map" && <MapScreen params={route.params} projects={projects} />}
      {screen === "recall" && <RecallScreen params={route.params} projects={projects} />}
      {screen === "sessions" && <SessionsScreen projects={projects} provider={overview.data?.provider ?? null} />}
      {screen === "review" && <ReviewScreen projects={projects} />}
    </Suspense>
  );

  return (
    <ConfigContext.Provider value={config}>
      <ToastProvider>
        {config.embed ? (
          <div className="embed-shell" data-screen={screen}>
            <TopBar nav={nav} active={screen} overview={overview.data} />
            <main className="main" aria-label="Memoripy">
              {body}
            </main>
          </div>
        ) : (
          <div className="shell" data-screen={screen}>
            <a className="skip-link" href="#main">
              Skip to content
            </a>
            <Sidebar nav={nav} active={screen} overview={overview.data} aeo={aeo} />
            <main id="main" className="main" tabIndex={-1}>
              {unauthorized ? <Gate kind="token" /> : offline ? <Gate kind="offline" /> : body}
            </main>
          </div>
        )}
      </ToastProvider>
    </ConfigContext.Provider>
  );
}

function ThemeSwitch({ fullWidth, compact }: { fullWidth?: boolean; compact?: boolean }) {
  const theme = useTheme();
  return (
    <SegmentedControl
      aria-label="Theme"
      size="sm"
      variant="tray"
      fullWidth={fullWidth}
      value={theme}
      onChange={(v) => setTheme(v === "light" ? "light" : "dark")}
      options={[
        { value: "light", label: compact ? undefined : "Light", ariaLabel: "Light", icon: <IconSun /> },
        { value: "dark", label: compact ? undefined : "Dark", ariaLabel: "Dark", icon: <IconMoon /> },
      ]}
    />
  );
}

function Sidebar({ nav, active, overview, aeo }: { nav: NavItem[]; active: Screen; overview: Overview | null; aeo: boolean }) {
  const reviewCount = overview?.counts.review ?? 0;
  const brand = getConfig().brand;
  return (
    <aside className="sidebar" aria-label="Memoripy">
      <div className="brand">
        <Logo />
        <div className="brand__text">
          <span className="brand__name">Memoripy</span>
          <span className="brand__sub">{aeo ? `AEO campaigns${brand ? ` · ${brand.name}` : ""}` : "Agent memory"}</span>
        </div>
      </div>

      <nav className="nav" aria-label="Screens">
        {nav.map((n) => (
          <Link key={n.screen} to={n.screen} className="nav__item" aria-current={active === n.screen ? "page" : undefined}>
            <span className="nav__icon">{n.icon}</span>
            <span className="nav__label">{n.label}</span>
            {n.screen === "review" && reviewCount > 0 && (
              <Badge tone="warning" count={reviewCount} aria-label={`${reviewCount} waiting for review`} className="nav__count" />
            )}
          </Link>
        ))}
      </nav>

      <div className="sidebar__foot">
        {overview?.provider && <ProviderStatus provider={overview.provider} />}
        {isMock() && (
          <p className="mock-note" title="Served from ui/src/mock.ts (or mock-aeo.ts). Remove ?mock= to use the real backend.">
            Mock data
          </p>
        )}
        <ThemeSwitch fullWidth />
      </div>
    </aside>
  );
}

/** Inside the host the embed sits in the host's own layout, so its screens are tabs along the top. */
function TopBar({ nav, active, overview }: { nav: NavItem[]; active: Screen; overview: Overview | null }) {
  const reviewCount = overview?.counts.review ?? 0;
  const brand = getConfig().brand;
  return (
    <header className="topbar">
      <div className="topbar__brand">
        <Logo size={24} />
        <span className="topbar__name">AEO console</span>
        {brand && <span className="topbar__sub">{brand.name}</span>}
      </div>
      <SegmentedControl
        aria-label="Screens"
        kind="tabs"
        variant="underline"
        size="sm"
        className="topbar__tabs"
        value={active}
        onChange={(v) => navigate(v as Screen)}
        options={nav.map((n) => ({
          value: n.screen,
          label: n.label,
          icon: n.icon,
          count: n.screen === "review" && reviewCount > 0 ? reviewCount : undefined,
        }))}
      />
      <div className="topbar__end">
        <ThemeSwitch compact />
      </div>
    </header>
  );
}

function ProviderStatus({ provider }: { provider: NonNullable<Overview["provider"]> }) {
  const t = providerText(provider);
  return (
    <div className="provider" title={[provider.detail, provider.model].filter(Boolean).join(" · ")}>
      <span className="provider__label">Reads sessions with</span>
      <Badge tone={t.tone} dot size="md">
        {t.label}
      </Badge>
    </div>
  );
}

function Gate({ kind }: { kind: "token" | "offline" }) {
  return (
    <div className="gate">
      <div className="gate__card">
        <h1>{kind === "token" ? "Open the link from your terminal" : "Memoripy isn't running"}</h1>
        {kind === "token" ? (
          <p>
            This page needs the private link that <code>memoripy ui</code> printed. It carries a one-time token, so other
            apps on this computer can't read your memory. Run it again and open the new link.
          </p>
        ) : (
          <p>The page can't reach the local Memoripy server. Start it again and open the link it prints.</p>
        )}
        <CodeBlock language="bash" code="memoripy ui" />
        <p className="gate__hint">
          Just looking around? Add <code>?mock=1</code> to the address to explore sample data.
        </p>
      </div>
    </div>
  );
}
