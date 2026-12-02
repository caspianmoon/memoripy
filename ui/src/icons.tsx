import type { SVGProps } from "react";

// 16px stroke icons, drawn inline (no icon font, no network).
type P = SVGProps<SVGSVGElement> & { size?: number };

function Svg({ size = 16, children, ...rest }: P) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      {...rest}
    >
      {children}
    </svg>
  );
}

export const IconOverview = (p: P) => (
  <Svg {...p}>
    <rect x="2" y="2" width="5" height="5" rx="1.4" />
    <rect x="9" y="2" width="5" height="5" rx="1.4" />
    <rect x="2" y="9" width="5" height="5" rx="1.4" />
    <rect x="9" y="9" width="5" height="5" rx="1.4" />
  </Svg>
);

export const IconMap = (p: P) => (
  <Svg {...p}>
    <circle cx="8" cy="8" r="2" />
    <circle cx="3" cy="4" r="1.3" />
    <circle cx="13" cy="3.5" r="1.3" />
    <circle cx="12.5" cy="12.5" r="1.3" />
    <circle cx="3.5" cy="12" r="1.3" />
    <path d="M4.1 4.8 6.4 6.8M11.9 4.4 9.6 6.6M11.6 11.6 9.5 9.4M4.5 11.1 6.5 9.3" />
  </Svg>
);

export const IconRecall = (p: P) => (
  <Svg {...p}>
    <circle cx="7" cy="7" r="4.25" />
    <path d="m10.2 10.2 3.3 3.3" />
  </Svg>
);

export const IconSessions = (p: P) => (
  <Svg {...p}>
    <rect x="1.75" y="2.75" width="12.5" height="10.5" rx="2" />
    <path d="m4.5 6.5 2 1.5-2 1.5M8 10h3.5" />
  </Svg>
);

export const IconReview = (p: P) => (
  <Svg {...p}>
    <path d="M8 1.9 13.2 4v3.6c0 3-2.2 5.4-5.2 6.4-3-1-5.2-3.4-5.2-6.4V4Z" />
    <path d="m5.8 8 1.6 1.6 2.9-3" />
  </Svg>
);

export const IconCampaign = (p: P) => (
  <Svg {...p}>
    <circle cx="8" cy="8" r="5.75" />
    <circle cx="8" cy="8" r="3" />
    <circle cx="8" cy="8" r="0.6" fill="currentColor" />
  </Svg>
);

export const IconSun = (p: P) => (
  <Svg {...p}>
    <circle cx="8" cy="8" r="2.8" />
    <path d="M8 1.5v1.3M8 13.2v1.3M1.5 8h1.3M13.2 8h1.3M3.4 3.4l.9.9M11.7 11.7l.9.9M3.4 12.6l.9-.9M11.7 4.3l.9-.9" />
  </Svg>
);

export const IconMoon = (p: P) => (
  <Svg {...p}>
    <path d="M13.3 9.6A5.6 5.6 0 0 1 6.4 2.7a5.6 5.6 0 1 0 6.9 6.9Z" />
  </Svg>
);

export const IconClose = (p: P) => (
  <Svg {...p}>
    <path d="m4 4 8 8M12 4l-8 8" />
  </Svg>
);

export const IconPlus = (p: P) => (
  <Svg {...p}>
    <path d="M8 3.5v9M3.5 8h9" />
  </Svg>
);

export const IconMinus = (p: P) => (
  <Svg {...p}>
    <path d="M3.5 8h9" />
  </Svg>
);

export const IconFit = (p: P) => (
  <Svg {...p}>
    <path d="M2.5 6V3.8c0-.7.6-1.3 1.3-1.3H6M10 2.5h2.2c.7 0 1.3.6 1.3 1.3V6M13.5 10v2.2c0 .7-.6 1.3-1.3 1.3H10M6 13.5H3.8c-.7 0-1.3-.6-1.3-1.3V10" />
  </Svg>
);

export const IconFilter = (p: P) => (
  <Svg {...p}>
    <path d="M2.5 4h11M4.5 8h7M6.5 12h3" />
  </Svg>
);

export const IconCheck = (p: P) => (
  <Svg {...p}>
    <path d="m3.5 8.4 2.9 2.8 6.1-6.4" />
  </Svg>
);

export const IconAlert = (p: P) => (
  <Svg {...p}>
    <path d="M7 2.6a1.2 1.2 0 0 1 2 0l5.2 9.2a1.2 1.2 0 0 1-1 1.8H2.8a1.2 1.2 0 0 1-1-1.8Z" />
    <path d="M8 6.2v3M8 11.4v.1" />
  </Svg>
);

export const IconDatabase = (p: P) => (
  <Svg {...p}>
    <ellipse cx="8" cy="3.8" rx="5" ry="1.8" />
    <path d="M3 3.8v8.4c0 1 2.2 1.8 5 1.8s5-.8 5-1.8V3.8M3 8c0 1 2.2 1.8 5 1.8S13 9 13 8" />
  </Svg>
);

export const IconQuote = (p: P) => (
  <Svg {...p}>
    <path d="M3 9.5c0-2.6 1.2-4.4 3.2-5.2M3 9.5h2.6v3H3ZM9.4 9.5c0-2.6 1.2-4.4 3.2-5.2M9.4 9.5H12v3H9.4Z" />
  </Svg>
);

export const IconPencil = (p: P) => (
  <Svg {...p}>
    <path d="M10.6 2.9a1.5 1.5 0 0 1 2.1 0l.4.4a1.5 1.5 0 0 1 0 2.1L6 12.5l-3.2.7.7-3.2Z" />
    <path d="m9.6 3.9 2.5 2.5" />
  </Svg>
);

export const IconTrash = (p: P) => (
  <Svg {...p}>
    <path d="M2.8 4.3h10.4M6.3 4.3V3c0-.4.3-.7.7-.7h2c.4 0 .7.3.7.7v1.3M4.2 4.3l.6 8.5c0 .6.5 1 1.1 1h4.2c.6 0 1-.4 1.1-1l.6-8.5" />
  </Svg>
);

export const IconArrowRight = (p: P) => (
  <Svg {...p}>
    <path d="M3 8h10M9.5 4.5 13 8l-3.5 3.5" />
  </Svg>
);

export const IconTerminal = (p: P) => (
  <Svg {...p}>
    <path d="m3 4.5 3.5 3.5L3 11.5M8 11.5h5" />
  </Svg>
);

export const IconRefresh = (p: P) => (
  <Svg {...p}>
    <path d="M13.2 8a5.2 5.2 0 1 1-1.5-3.7" />
    <path d="M13.3 2.6v2.8h-2.8" />
  </Svg>
);

export const IconFolder = (p: P) => (
  <Svg {...p}>
    <path d="M2 4.6c0-.8.6-1.4 1.4-1.4h2.4l1.4 1.5h5.4c.8 0 1.4.6 1.4 1.4v5.5c0 .8-.6 1.4-1.4 1.4H3.4c-.8 0-1.4-.6-1.4-1.4Z" />
  </Svg>
);

export const IconFolderOpen = (p: P) => (
  <Svg {...p}>
    <path d="M2 11.4V4.6c0-.8.6-1.4 1.4-1.4h2.4l1.4 1.5h4.4c.8 0 1.4.6 1.4 1.4v.6" />
    <path d="M2 11.4 3.6 7.3c.2-.4.6-.7 1-.7h8.9c.5 0 .9.5.7 1l-1.4 4c-.2.5-.6.8-1.1.8H3.3c-.8 0-1.3-.4-1.3-1Z" />
  </Svg>
);

export const IconHistory = (p: P) => (
  <Svg {...p}>
    <path d="M2.6 8a5.4 5.4 0 1 0 1.6-3.8" />
    <path d="M2.4 2.6v2.8h2.8M8 5.2V8l2 1.4" />
  </Svg>
);

export const IconLink = (p: P) => (
  <Svg {...p}>
    <path d="M6.6 9.4a2.6 2.6 0 0 0 3.7 0l2.3-2.3a2.6 2.6 0 0 0-3.7-3.7l-.7.7" />
    <path d="M9.4 6.6a2.6 2.6 0 0 0-3.7 0L3.4 8.9a2.6 2.6 0 0 0 3.7 3.7l.7-.7" />
  </Svg>
);

export const IconLayers = (p: P) => (
  <Svg {...p}>
    <path d="m8 2 6 3.2-6 3.2-6-3.2Z" />
    <path d="m2 8.2 6 3.2 6-3.2M2 11l6 3.2 6-3.2" />
  </Svg>
);

export const IconList = (p: P) => (
  <Svg {...p}>
    <path d="M5.5 4h8M5.5 8h8M5.5 12h8M2.5 4h.1M2.5 8h.1M2.5 12h.1" />
  </Svg>
);

export const IconSpark = (p: P) => (
  <Svg {...p}>
    <path d="M8 2.2v3M8 10.8v3M2.2 8h3M10.8 8h3" />
    <circle cx="8" cy="8" r="1.6" />
  </Svg>
);

export const IconToken = (p: P) => (
  <Svg {...p}>
    <rect x="2.2" y="3.2" width="11.6" height="9.6" rx="2" />
    <path d="M5 6.4h6M5 9.6h3.6" />
  </Svg>
);

export const IconExternal = (p: P) => (
  <Svg {...p}>
    <path d="M9.5 2.5h4v4M13.5 2.5 8 8M11.5 9.5v2.7c0 .7-.6 1.3-1.3 1.3H3.8c-.7 0-1.3-.6-1.3-1.3V5.8c0-.7.6-1.3 1.3-1.3h2.7" />
  </Svg>
);

/** The Memoripy mark: a hub with four memories around it. */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect width="32" height="32" rx="8" fill="var(--logo-bg)" />
      <g fill="none" stroke="var(--logo-line)" strokeWidth="1.4">
        <path d="M10 11 16 16 22 10M16 16 12 22M16 16 23 21" />
      </g>
      <circle cx="16" cy="16" r="4" fill="var(--logo-hub)" />
      <circle cx="10" cy="11" r="2.4" fill="var(--kind-constraint)" />
      <circle cx="22" cy="10" r="2.4" fill="var(--kind-preference)" />
      <circle cx="12" cy="22" r="2.4" fill="var(--kind-decision)" />
      <circle cx="23" cy="21" r="2.4" fill="var(--kind-lesson)" />
    </svg>
  );
}
