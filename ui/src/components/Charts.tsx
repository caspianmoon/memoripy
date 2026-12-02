import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { fmtDate, fmtInt } from "../lib/format";

/** Width of an element, live (charts draw to their container's width). */
function useWidth<T extends HTMLElement>(initial = 600) {
  const ref = useRef<T>(null);
  const [w, setW] = useState(initial);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth || initial));
    ro.observe(el);
    setW(el.clientWidth || initial);
    return () => ro.disconnect();
  }, [initial]);
  return [ref, w] as const;
}

const niceMax = (v: number) => {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  const n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
};
const shortDate = (iso: string) => fmtDate(iso, { day: "numeric", month: "short" });

export type LineSeries = { key: string; label: string; color: string; dashed?: boolean; values: Array<number | null> };

/**
 * Lines over weeks on one axis, with a recessive grid, direct labels at the ends, an optional
 * marker (the day a change went live) and a crosshair readout on hover.
 */
export function LineChart({
  labels,
  series,
  height = 220,
  unit = "",
  marker,
  max: forcedMax,
  readout,
  ariaLabel,
}: {
  labels: string[];
  series: LineSeries[];
  height?: number;
  unit?: string;
  marker?: { index: number; label: string } | null;
  max?: number;
  readout?: (i: number) => ReactNode;
  ariaLabel: string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const pad = { l: 36, r: 76, t: 14, b: 26 };
  const plotW = Math.max(60, width - pad.l - pad.r);
  const plotH = height - pad.t - pad.b;
  const all = series.flatMap((s) => s.values.filter((v): v is number => v != null));
  const max = forcedMax ?? niceMax(Math.max(1, ...all) * 1.1);
  const n = labels.length;
  const x = (i: number) => pad.l + (n <= 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const y = (v: number) => pad.t + plotH - (v / max) * plotH;
  // quarters, or fifths when quarters would not be whole numbers (max 10 → 0, 2, 4, 6, 8, 10)
  const ticks = (max % 4 !== 0 && max % 5 === 0 ? [0, 0.2, 0.4, 0.6, 0.8, 1] : [0, 0.25, 0.5, 0.75, 1]).map((t) => t * max);
  const path = (vals: Array<number | null>) => {
    let d = "";
    vals.forEach((v, i) => {
      if (v == null) return;
      d += `${d && vals[i - 1] != null ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
    });
    return d;
  };
  const step = Math.max(1, Math.ceil(n / Math.max(2, Math.floor(plotW / 70))));
  return (
    <div className="chart" ref={ref}>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={ariaLabel}
        onPointerMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const i = Math.round(((e.clientX - r.left - pad.l) / plotW) * (n - 1));
          setHover(i >= 0 && i < n ? i : null);
        }}
        onPointerLeave={() => setHover(null)}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line className="chart__grid" x1={pad.l} x2={pad.l + plotW} y1={y(t)} y2={y(t)} />
            <text className="chart__tick" x={pad.l - 6} y={y(t)} dy="0.32em" textAnchor="end">
              {fmtInt(t)}
              {unit}
            </text>
          </g>
        ))}
        {labels.map((l, i) =>
          i % step === 0 ? (
            <text key={l + i} className="chart__tick" x={x(i)} y={height - 8} textAnchor="middle">
              {shortDate(l)}
            </text>
          ) : null,
        )}
        {marker && marker.index >= 0 && marker.index < n && (
          <g className="chart__marker">
            <line x1={x(marker.index)} x2={x(marker.index)} y1={pad.t} y2={pad.t + plotH} />
            <text x={x(marker.index) + 4} y={pad.t + 10}>
              {marker.label}
            </text>
          </g>
        )}
        {series.map((s) => (
          <path key={s.key} d={path(s.values)} className="chart__line" style={{ stroke: s.color }} strokeDasharray={s.dashed ? "5 4" : undefined} />
        ))}
        {series.map((s) => {
          const last = [...s.values].reverse().findIndex((v) => v != null);
          if (last < 0) return null;
          const i = s.values.length - 1 - last;
          return (
            <g key={`${s.key}-end`}>
              <circle cx={x(i)} cy={y(s.values[i]!)} r={3.5} style={{ fill: s.color }} className="chart__end" />
              <text className="chart__label" x={x(i) + 8} y={y(s.values[i]!)} dy="0.32em">
                {s.label}
              </text>
            </g>
          );
        })}
        {hover != null && (
          <g className="chart__hover">
            <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={pad.t + plotH} />
            {series.map((s) =>
              s.values[hover] != null ? <circle key={s.key} cx={x(hover)} cy={y(s.values[hover]!)} r={4} style={{ fill: s.color }} /> : null,
            )}
          </g>
        )}
      </svg>
      {hover != null && (
        <div className="chart__tip" style={{ left: Math.min(width - 190, Math.max(0, x(hover) + 10)) }}>
          <p className="chart__tip-title">Week of {shortDate(labels[hover])}</p>
          {readout
            ? readout(hover)
            : series.map((s) => (
                <p key={s.key}>
                  <span className="chart__swatch" style={{ background: s.color }} /> {s.label}: {s.values[hover] == null ? "—" : `${fmtInt(s.values[hover]!)}${unit}`}
                </p>
              ))}
        </div>
      )}
    </div>
  );
}

/** One measure per week as bars, with a readout on hover. */
export function BarChart({
  labels,
  values,
  color,
  height = 200,
  readout,
  ariaLabel,
}: {
  labels: string[];
  values: number[];
  color: string;
  height?: number;
  readout?: (i: number) => ReactNode;
  ariaLabel: string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const pad = { l: 36, r: 8, t: 10, b: 26 };
  const plotW = Math.max(60, width - pad.l - pad.r);
  const plotH = height - pad.t - pad.b;
  const max = useMemo(() => niceMax(Math.max(1, ...values) * 1.05), [values]);
  const n = values.length;
  const slot = plotW / Math.max(1, n);
  const bw = Math.max(2, slot - 2);
  const y = (v: number) => pad.t + plotH - (v / max) * plotH;
  const step = Math.max(1, Math.ceil(n / Math.max(2, Math.floor(plotW / 70))));
  return (
    <div className="chart" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={ariaLabel} onPointerLeave={() => setHover(null)}>
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line className="chart__grid" x1={pad.l} x2={pad.l + plotW} y1={y(t * max)} y2={y(t * max)} />
            <text className="chart__tick" x={pad.l - 6} y={y(t * max)} dy="0.32em" textAnchor="end">
              {fmtInt(t * max)}
            </text>
          </g>
        ))}
        {values.map((v, i) => {
          const h = Math.max(v > 0 ? 2 : 0, plotH - (y(v) - pad.t));
          return (
            <g key={i} onPointerEnter={() => setHover(i)}>
              <rect x={pad.l + i * slot} y={pad.t} width={slot} height={plotH} fill="transparent" />
              <rect
                className="chart__bar"
                x={pad.l + i * slot + 1}
                y={pad.t + plotH - h}
                width={bw}
                height={h}
                rx={Math.min(3, bw / 2)}
                style={{ fill: color, opacity: hover == null || hover === i ? 1 : 0.45 }}
              />
            </g>
          );
        })}
        {labels.map((l, i) =>
          i % step === 0 ? (
            <text key={l + i} className="chart__tick" x={pad.l + i * slot + slot / 2} y={height - 8} textAnchor="middle">
              {shortDate(l)}
            </text>
          ) : null,
        )}
      </svg>
      {hover != null && (
        <div className="chart__tip" style={{ left: Math.min(width - 190, Math.max(0, pad.l + hover * slot + slot)) }}>
          <p className="chart__tip-title">Week of {shortDate(labels[hover])}</p>
          {readout ? readout(hover) : <p>{fmtInt(values[hover])}</p>}
        </div>
      )}
    </div>
  );
}
