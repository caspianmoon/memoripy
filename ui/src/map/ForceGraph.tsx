import { memo, useCallback, useEffect, useId, useImperativeHandle, useLayoutEffect, useRef, type KeyboardEvent as ReactKeyboardEvent, type Ref } from "react";
import { forceCollide, forceLink, forceManyBody, forceSimulation, type Simulation } from "d3-force";
import type { Kind, Verdict } from "../types";
import { neighbourhood, type Model, type SimLink, type SimNode } from "./model";

export type GraphHandle = {
  zoomBy: (factor: number) => void;
  fit: () => void;
  centerOn: (id: string, minZoom?: number) => void;
};

export type HoverInfo = { node: SimNode; x: number; y: number } | null;

type Props = {
  model: Model;
  positions: Map<string, { x: number; y: number }>;
  selectedId: string | null;
  /** highlight one legend group: a kind, or truth/current/outdated/wrong/none in AEO */
  focusKind: string | null;
  searchIds: Set<string> | null;
  reducedMotion: boolean;
  /** px of the canvas covered by overlays, so fitting and centring use the visible part */
  insets: { top: number; right: number; bottom: number; left: number };
  onSelect: (id: string | null) => void;
  onHubClick: (id: string) => void;
  onHover: (info: HoverInfo) => void;
  ariaLabel: string;
  ref?: Ref<GraphHandle>;
};

type T = { x: number; y: number; k: number };
const MIN_K = 0.2;
const MAX_K = 4;
const clampK = (k: number) => Math.max(MIN_K, Math.min(MAX_K, k));
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

/**
 * Pulls each node toward the centre of its hub(s); hubs are live objects, so a dragged hub takes its cluster along.
 * Memories in several projects sit between their hubs, but never inside the personal cluster in the middle.
 */
function anchorForce(model: Model, strength: number) {
  let nodes: SimNode[] = [];
  const force = (alpha: number) => {
    const p = model.personal;
    for (const n of nodes) {
      if (n.type === "project" || !n.anchors.length) continue;
      let ax = 0;
      let ay = 0;
      for (const a of n.anchors) {
        ax += a.x ?? 0;
        ay += a.y ?? 0;
      }
      ax /= n.anchors.length;
      ay /= n.anchors.length;
      if (n.anchors.length > 1 && p && model.bridgeMin > 0) {
        const dx = ax - (p.x ?? 0);
        const dy = ay - (p.y ?? 0);
        const d = Math.hypot(dx, dy);
        if (d < model.bridgeMin) {
          const ux = d > 1 ? dx / d : 1;
          const uy = d > 1 ? dy / d : 0;
          ax = (p.x ?? 0) + ux * model.bridgeMin;
          ay = (p.y ?? 0) + uy * model.bridgeMin;
        }
      }
      const s = n.anchors.length > 1 ? strength * 3 : n.type === "session" ? strength * 0.8 : strength;
      n.vx = (n.vx ?? 0) + (ax - (n.x ?? 0)) * s * alpha;
      n.vy = (n.vy ?? 0) + (ay - (n.y ?? 0)) * s * alpha;
    }
  };
  force.initialize = (ns: SimNode[]) => {
    nodes = ns;
  };
  return force;
}

/** Keeps each memory near its preferred distance from its single hub, so clusters open into an even disc. */
function orbitForce(strength: number) {
  let nodes: SimNode[] = [];
  const force = (alpha: number) => {
    for (const n of nodes) {
      if (n.type === "project" || n.anchors.length !== 1 || !n.orbit) continue;
      const h = n.anchors[0];
      const dx = (n.x ?? 0) - (h.x ?? 0);
      const dy = (n.y ?? 0) - (h.y ?? 0);
      const d = Math.hypot(dx, dy) || 1;
      const k = ((n.orbit - d) / d) * (n.follows ? strength * 0.25 : strength) * alpha;
      n.vx = (n.vx ?? 0) + dx * k;
      n.vy = (n.vy ?? 0) + dy * k;
    }
  };
  force.initialize = (ns: SimNode[]) => {
    nodes = ns;
  };
  return force;
}

export function ForceGraph(props: Props) {
  const { model, positions, reducedMotion, ref } = props;
  const svgRef = useRef<SVGSVGElement>(null);
  const vpRef = useRef<SVGGElement>(null);
  const t = useRef<T>({ x: 0, y: 0, k: 1 });
  const size = useRef({ w: 0, h: 0 });
  const anim = useRef<number | null>(null);
  const sim = useRef<Simulation<SimNode, SimLink> | null>(null);
  const nodeEls = useRef(new Map<string, SVGGElement>());
  const linkEls = useRef(new Map<string, SVGLineElement>());
  const haloEls = useRef(new Map<string, SVGCircleElement>());
  const hubLabelEls = useRef(new Map<string, SVGGElement>());
  const hoverId = useRef<string | null>(null);
  const interacted = useRef(false);
  const fitted = useRef(false);
  const propsRef = useRef(props);
  propsRef.current = props;
  const uid = `g${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;

  /* ---------------- camera */

  const applyTransform = useCallback(() => {
    const { x, y, k } = t.current;
    vpRef.current?.setAttribute("transform", `translate(${x.toFixed(2)},${y.toFixed(2)}) scale(${k.toFixed(4)})`);
    const svg = svgRef.current;
    if (svg) {
      svg.style.setProperty("--k", String(k));
      svg.dataset.zoom = k < 1.3 ? "1" : k < 2.2 ? "2" : "3";
    }
  }, []);

  const animateTo = useCallback(
    (target: T, ms = 650) => {
      if (anim.current) cancelAnimationFrame(anim.current);
      if (propsRef.current.reducedMotion || ms <= 0) {
        t.current = target;
        applyTransform();
        return;
      }
      const from = { ...t.current };
      const start = performance.now();
      const step = (now: number) => {
        const p = Math.min(1, (now - start) / ms);
        const e = ease(p);
        t.current = { x: from.x + (target.x - from.x) * e, y: from.y + (target.y - from.y) * e, k: from.k + (target.k - from.k) * e };
        applyTransform();
        anim.current = p < 1 ? requestAnimationFrame(step) : null;
      };
      anim.current = requestAnimationFrame(step);
    },
    [applyTransform],
  );

  const visibleBox = () => {
    const { insets } = propsRef.current;
    const { w, h } = size.current;
    return { x0: insets.left, y0: insets.top, w: Math.max(120, w - insets.left - insets.right), h: Math.max(120, h - insets.top - insets.bottom) };
  };

  const fitTo = useCallback(
    (b: { minX: number; minY: number; maxX: number; maxY: number }, ms: number) => {
      const v = visibleBox();
      const pad = 36;
      const bw = Math.max(40, b.maxX - b.minX);
      const bh = Math.max(40, b.maxY - b.minY);
      const k = clampK(Math.min((v.w - pad * 2) / bw, (v.h - pad * 2) / bh, 1.8));
      const cx = (b.minX + b.maxX) / 2;
      const cy = (b.minY + b.maxY) / 2;
      animateTo({ k, x: v.x0 + v.w / 2 - cx * k, y: v.y0 + v.h / 2 - cy * k }, ms);
    },
    [animateTo],
  );

  const nodeBounds = useCallback(() => {
    const m = propsRef.current.model;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const n of m.nodes) {
      const r = n.type === "project" ? n.r + 30 : n.r + 6;
      minX = Math.min(minX, (n.x ?? 0) - r);
      maxX = Math.max(maxX, (n.x ?? 0) + r);
      minY = Math.min(minY, (n.y ?? 0) - r);
      maxY = Math.max(maxY, (n.y ?? 0) + r + (n.type === "project" ? 14 : 0));
    }
    if (!Number.isFinite(minX)) return { minX: -200, minY: -200, maxX: 200, maxY: 200 };
    return { minX, minY, maxX, maxY };
  }, []);

  /** Where the clusters will end up: hub anchors ± their estimated radius (so the first frame is already framed). */
  const plannedBounds = useCallback(() => {
    const m = propsRef.current.model;
    if (!m.hubs.length) return nodeBounds();
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const h of m.hubs) {
      const r = m.clusterRadius.get(h.id) ?? 100;
      minX = Math.min(minX, (h.x ?? 0) - r);
      maxX = Math.max(maxX, (h.x ?? 0) + r);
      minY = Math.min(minY, (h.y ?? 0) - r);
      maxY = Math.max(maxY, (h.y ?? 0) + r);
    }
    return { minX, minY, maxX, maxY };
  }, [nodeBounds]);

  const screenOf = (n: SimNode) => ({ x: (n.x ?? 0) * t.current.k + t.current.x, y: (n.y ?? 0) * t.current.k + t.current.y });

  useImperativeHandle(
    ref,
    () => ({
      zoomBy: (f: number) => {
        interacted.current = true;
        const v = visibleBox();
        const cx = v.x0 + v.w / 2;
        const cy = v.y0 + v.h / 2;
        const k = clampK(t.current.k * f);
        const r = k / t.current.k;
        animateTo({ k, x: cx - (cx - t.current.x) * r, y: cy - (cy - t.current.y) * r }, 260);
      },
      fit: () => {
        interacted.current = false;
        fitTo(nodeBounds(), 600);
      },
      centerOn: (id: string, minZoom = 1.4) => {
        const n = propsRef.current.model.byId.get(id);
        if (!n) return;
        interacted.current = true;
        const v = visibleBox();
        const k = Math.max(t.current.k, minZoom);
        animateTo({ k, x: v.x0 + v.w / 2 - (n.x ?? 0) * k, y: v.y0 + v.h / 2 - (n.y ?? 0) * k }, 700);
      },
    }),
    [animateTo, fitTo, nodeBounds],
  );

  /* ---------------- drawing */

  const draw = useCallback(() => {
    const m = propsRef.current.model;
    for (const n of m.nodes) {
      const el = nodeEls.current.get(n.id);
      if (el) el.setAttribute("transform", `translate(${(n.x ?? 0).toFixed(1)},${(n.y ?? 0).toFixed(1)})`);
    }
    for (const h of m.hubs) {
      const t = `translate(${(h.x ?? 0).toFixed(1)},${(h.y ?? 0).toFixed(1)})`;
      haloEls.current.get(h.id)?.setAttribute("transform", t);
      hubLabelEls.current.get(h.id)?.setAttribute("transform", t);
    }
    for (const l of m.links) {
      const el = linkEls.current.get(l.id);
      if (!el) continue;
      let x1 = l.source.x ?? 0;
      let y1 = l.source.y ?? 0;
      let x2 = l.target.x ?? 0;
      let y2 = l.target.y ?? 0;
      if (l.type === "replaced_by") {
        // stop short of both shapes, so the arrow head is visible
        const dx = x2 - x1;
        const dy = y2 - y1;
        const d = Math.hypot(dx, dy) || 1;
        const a = l.source.r + 2;
        const b = l.target.r + 3;
        if (d > a + b) {
          x1 += (dx / d) * a;
          y1 += (dy / d) * a;
          x2 -= (dx / d) * b;
          y2 -= (dy / d) * b;
        }
      }
      el.setAttribute("x1", x1.toFixed(1));
      el.setAttribute("y1", y1.toFixed(1));
      el.setAttribute("x2", x2.toFixed(1));
      el.setAttribute("y2", y2.toFixed(1));
    }
  }, []);

  const savePositions = useCallback(() => {
    for (const n of propsRef.current.model.nodes) if (n.x != null && n.y != null) positions.set(n.id, { x: n.x, y: n.y });
  }, [positions]);

  /* ---------------- highlight */

  const applyHighlight = useCallback(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const { model: m, selectedId, focusKind, searchIds } = propsRef.current;
    let on: Set<string> | null = null;
    let mode = "";
    let focal: string | null = null;
    const hv = hoverId.current && m.byId.has(hoverId.current) ? hoverId.current : null;
    if (hv) {
      on = neighbourhood(m, hv);
      const hn = m.byId.get(hv)!;
      mode = hn.type === "project" || hn.actionId ? "hover-hub" : "hover";
      focal = hv;
    } else if (focusKind) {
      on = new Set(m.nodes.filter((n) => n.legend === focusKind || n.type === "project").map((n) => n.id));
      mode = "focus";
    } else if (searchIds) {
      on = new Set([...searchIds, ...m.hubs.map((h) => h.id)]);
      mode = "search";
    } else if (selectedId && m.byId.has(selectedId)) {
      on = neighbourhood(m, selectedId);
      mode = m.byId.get(selectedId)!.actionId ? "select-quiet" : "select";
      focal = selectedId;
    }
    if (mode) svg.dataset.dim = mode;
    else delete svg.dataset.dim;
    for (const [id, el] of nodeEls.current) {
      el.classList.toggle("is-on", !!on?.has(id));
      el.classList.toggle("is-selected", id === selectedId);
      el.classList.toggle("is-hover", id === hv);
    }
    for (const [id, el] of hubLabelEls.current) el.classList.toggle("is-on", !!on?.has(id));
    for (const l of m.links) {
      const el = linkEls.current.get(l.id);
      if (!el) continue;
      let lit = !!on && on.has(l.source.id) && on.has(l.target.id);
      if (lit && focal && (mode === "hover" || mode === "select"))
        lit = l.source.id === focal || l.target.id === focal || l.type === "replaced_by";
      el.classList.toggle("is-on", lit);
    }
  }, []);

  useEffect(() => {
    applyHighlight();
  }, [props.selectedId, props.focusKind, props.searchIds, model, applyHighlight]);

  /* ---------------- simulation */

  useLayoutEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    size.current = { w: rect.width, h: rect.height };

    const fresh = model.nodes.filter((n) => n.type !== "project" && !positions.has(n.id)).length;
    const mostlyKnown = fresh < model.nodes.length * 0.3;

    const s = forceSimulation<SimNode, SimLink>(model.nodes)
      .velocityDecay(0.42)
      .alphaDecay(0.022)
      .alpha(mostlyKnown ? 0.3 : 1)
      .force(
        "charge",
        forceManyBody<SimNode>()
          .strength((n) => (n.type === "project" ? -60 : n.type === "session" ? -8 : n.actionId ? -40 : n.truth ? -70 : -7 - n.r * 0.9))
          .distanceMax(180)
          .theta(0.9),
      )
      .force(
        "collide",
        forceCollide<SimNode>((n) => (n.type === "project" ? n.r + 22 : n.r + 2.6))
          .strength(0.85)
          .iterations(2),
      )
      .force(
        "link",
        forceLink<SimNode, SimLink>(model.links.filter((l) => l.type !== "in_project"))
          .distance((l) =>
            l.type === "replaced_by" ? 26 + l.source.r + l.target.r : l.type === "compares" ? 38 + l.source.r + l.target.r : l.type === "targets" ? 90 : l.type === "related" ? 70 : 46,
          )
          .strength((l) => (l.type === "replaced_by" ? 0.35 : l.type === "compares" ? 0.16 : l.type === "targets" ? 0.02 : l.type === "related" ? 0.015 : 0.03)),
      )
      .force("anchor", anchorForce(model, 0.03))
      .force("orbit", orbitForce(0.12))
      .on("tick", draw)
      .on("end", () => {
        savePositions();
        if (!interacted.current) fitTo(nodeBounds(), 900);
      });
    sim.current = s;

    if (!fitted.current || !mostlyKnown) {
      fitTo(plannedBounds(), 0);
      fitted.current = true;
    }

    if (propsRef.current.reducedMotion) {
      s.stop();
      s.alpha(1);
      for (let i = 0; i < 320; i++) s.tick();
      draw();
      savePositions();
      if (!interacted.current) fitTo(nodeBounds(), 0);
    } else {
      draw();
    }
    applyHighlight();

    return () => {
      s.stop();
      savePositions();
      sim.current = null;
    };
  }, [model, positions, draw, fitTo, nodeBounds, plannedBounds, savePositions, applyHighlight]);

  // Track the canvas size; re-fit while the user hasn't moved the camera
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const ro = new ResizeObserver(() => {
      const r = svg.getBoundingClientRect();
      size.current = { w: r.width, h: r.height };
      if (!interacted.current) fitTo(sim.current && sim.current.alpha() > 0.05 ? plannedBounds() : nodeBounds(), 0);
    });
    ro.observe(svg);
    return () => ro.disconnect();
  }, [fitTo, nodeBounds, plannedBounds]);

  /* ---------------- pointer: pan, zoom, drag, click, hover */

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      interacted.current = true;
      if (anim.current) cancelAnimationFrame(anim.current);
      const r = svg.getBoundingClientRect();
      const px = e.clientX - r.left;
      const py = e.clientY - r.top;
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      const k = clampK(t.current.k * Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.0016)));
      const f = k / t.current.k;
      t.current = { k, x: px - (px - t.current.x) * f, y: py - (py - t.current.y) * f };
      applyTransform();
      propsRef.current.onHover(null);
    };
    svg.addEventListener("wheel", onWheel, { passive: false });

    type Drag = { mode: "node" | "pan"; id?: string; sx: number; sy: number; ox: number; oy: number; moved: boolean; pointer: number };
    let drag: Drag | null = null;

    const toGraph = (clientX: number, clientY: number) => {
      const r = svg.getBoundingClientRect();
      return { x: (clientX - r.left - t.current.x) / t.current.k, y: (clientY - r.top - t.current.y) / t.current.k };
    };

    const onDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const target = (e.target as Element).closest<SVGGElement>("[data-id]");
      drag = {
        mode: target ? "node" : "pan",
        id: target?.dataset.id,
        sx: e.clientX,
        sy: e.clientY,
        ox: t.current.x,
        oy: t.current.y,
        moved: false,
        pointer: e.pointerId,
      };
      svg.setPointerCapture(e.pointerId);
    };

    const onMove = (e: PointerEvent) => {
      if (!drag || e.pointerId !== drag.pointer) return;
      const dx = e.clientX - drag.sx;
      const dy = e.clientY - drag.sy;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      if (!drag.moved) {
        drag.moved = true;
        interacted.current = true;
        hoverId.current = null;
        propsRef.current.onHover(null);
        svg.classList.add(drag.mode === "pan" ? "is-panning" : "is-dragging");
        if (drag.mode === "node" && sim.current && !propsRef.current.reducedMotion) sim.current.alphaTarget(0.12).restart();
      }
      if (drag.mode === "pan") {
        if (anim.current) cancelAnimationFrame(anim.current);
        t.current = { ...t.current, x: drag.ox + dx, y: drag.oy + dy };
        applyTransform();
      } else if (drag.id) {
        const n = propsRef.current.model.byId.get(drag.id);
        if (!n) return;
        const g = toGraph(e.clientX, e.clientY);
        n.fx = g.x;
        n.fy = g.y;
        if (propsRef.current.reducedMotion && sim.current) {
          n.x = g.x;
          n.y = g.y;
          sim.current.alpha(0.3);
          sim.current.tick(3);
          draw();
        }
      }
    };

    const onUp = (e: PointerEvent) => {
      if (!drag || e.pointerId !== drag.pointer) return;
      const d = drag;
      drag = null;
      svg.classList.remove("is-panning", "is-dragging");
      try {
        svg.releasePointerCapture(e.pointerId);
      } catch {
        /* already released */
      }
      const p = propsRef.current;
      if (d.mode === "node" && d.id) {
        const n = p.model.byId.get(d.id);
        if (!n) return;
        if (d.moved) {
          if (n.type !== "project") {
            n.fx = null;
            n.fy = null;
          }
          sim.current?.alphaTarget(0);
          savePositions();
          return;
        }
        if (n.type === "memory") p.onSelect(n.id);
        else if (n.type === "project" && !n.synthetic) p.onHubClick(n.id);
      } else if (!d.moved) {
        p.onSelect(null);
      }
    };

    const onOver = (e: PointerEvent) => {
      if (drag?.moved) return;
      const target = (e.target as Element).closest<SVGGElement>("[data-id]");
      const id = target?.dataset.id ?? null;
      if (id === hoverId.current) return;
      hoverId.current = id;
      applyHighlight();
      const n = id ? propsRef.current.model.byId.get(id) : null;
      if (n) {
        const s = screenOf(n);
        propsRef.current.onHover({ node: n, x: s.x, y: s.y });
      } else propsRef.current.onHover(null);
    };
    const onLeave = () => {
      if (drag?.moved) return;
      hoverId.current = null;
      applyHighlight();
      propsRef.current.onHover(null);
    };

    svg.addEventListener("pointerdown", onDown);
    svg.addEventListener("pointermove", onMove);
    svg.addEventListener("pointerup", onUp);
    svg.addEventListener("pointercancel", onUp);
    svg.addEventListener("pointerover", onOver);
    svg.addEventListener("pointerleave", onLeave);
    return () => {
      svg.removeEventListener("wheel", onWheel);
      svg.removeEventListener("pointerdown", onDown);
      svg.removeEventListener("pointermove", onMove);
      svg.removeEventListener("pointerup", onUp);
      svg.removeEventListener("pointercancel", onUp);
      svg.removeEventListener("pointerover", onOver);
      svg.removeEventListener("pointerleave", onLeave);
    };
  }, [applyTransform, applyHighlight, draw, savePositions]);

  const onKeyDown = (e: ReactKeyboardEvent<SVGSVGElement>) => {
    const pan = (dx: number, dy: number) => {
      interacted.current = true;
      animateTo({ ...t.current, x: t.current.x + dx, y: t.current.y + dy }, 160);
    };
    const handle = ref && typeof ref === "object" ? (ref.current as GraphHandle | null) : null;
    switch (e.key) {
      case "+":
      case "=":
        handle?.zoomBy(1.3);
        break;
      case "-":
      case "_":
        handle?.zoomBy(1 / 1.3);
        break;
      case "0":
        handle?.fit();
        break;
      case "ArrowLeft":
        pan(80, 0);
        break;
      case "ArrowRight":
        pan(-80, 0);
        break;
      case "ArrowUp":
        pan(0, 80);
        break;
      case "ArrowDown":
        pan(0, -80);
        break;
      case "Escape":
        propsRef.current.onSelect(null);
        break;
      default:
        return;
    }
    e.preventDefault();
  };

  useEffect(() => () => {
    if (anim.current) cancelAnimationFrame(anim.current);
  }, []);

  return (
    <svg
      ref={svgRef}
      className="graph"
      role="application"
      aria-roledescription="memory map"
      aria-label={props.ariaLabel}
      tabIndex={0}
      onKeyDown={onKeyDown}
      data-reduced={reducedMotion || undefined}
    >
      <defs>
        <marker id={`${uid}-arrow`} viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto">
          <path d="M1 1.2 9 5 1 8.8Z" className="arrow-head" />
        </marker>
        <radialGradient id={`${uid}-halo`}>
          <stop offset="0%" className="halo-stop-0" />
          <stop offset="100%" className="halo-stop-1" />
        </radialGradient>
      </defs>
      <g ref={vpRef}>
        <Layer
          model={model}
          arrowId={`${uid}-arrow`}
          haloId={`${uid}-halo`}
          nodeEls={nodeEls.current}
          linkEls={linkEls.current}
          haloEls={haloEls.current}
          hubLabelEls={hubLabelEls.current}
        />
      </g>
    </svg>
  );
}

/* ---------------- static layer: rendered once per model; positions are set imperatively */

const Layer = memo(function Layer({
  model,
  arrowId,
  haloId,
  nodeEls,
  linkEls,
  haloEls,
  hubLabelEls,
}: {
  model: Model;
  arrowId: string;
  haloId: string;
  nodeEls: Map<string, SVGGElement>;
  linkEls: Map<string, SVGLineElement>;
  haloEls: Map<string, SVGCircleElement>;
  hubLabelEls: Map<string, SVGGElement>;
}) {
  const reg = (id: string) => (el: SVGGElement | null) => {
    if (el) nodeEls.set(id, el);
    else nodeEls.delete(id);
  };
  const regL = (id: string) => (el: SVGLineElement | null) => {
    if (el) linkEls.set(id, el);
    else linkEls.delete(id);
  };
  const sessions = model.nodes.filter((n) => n.type === "session");
  const memories = model.nodes.filter((n) => n.type === "memory");
  // replaced ones first, actions last, so current memories and actions draw on top
  const rank = (n: SimNode) => (n.status === "superseded" ? 0 : n.actionId ? 2 : 1);
  memories.sort((a, b) => rank(a) - rank(b));
  const hubs = model.hubs;
  return (
    <>
      <g className="links">
        {model.links.map((l) => (
          <line key={l.id} ref={regL(l.id)} className={`link link--${l.type}`} markerEnd={l.type === "replaced_by" ? `url(#${arrowId})` : undefined} />
        ))}
      </g>
      <g className="hub-halos" aria-hidden="true">
        {hubs.map((h) => (
          <circle
            key={h.id}
            ref={(el) => {
              if (el) haloEls.set(h.id, el);
              else haloEls.delete(h.id);
            }}
            className={`hub-halo${h.synthetic ? " hub-halo--personal" : ""}`}
            r={h.r * 2.8}
            fill={`url(#${haloId})`}
          />
        ))}
      </g>
      <g className="nodes">
        {hubs.map((h) => (
          <g key={h.id} ref={reg(h.id)} className={`node node--hub${h.synthetic ? " node--personal" : ""}`} data-id={h.id} aria-label={h.label}>
            <circle className="hub-core" r={h.r} />
            <text className="hub-count" dy="0.36em" textAnchor="middle" style={{ fontSize: Math.max(9, h.r * 0.56) }}>
              {h.count}
            </text>
          </g>
        ))}
        {sessions.map((n) => (
          <g key={n.id} ref={reg(n.id)} className="node node--session" data-id={n.id} data-app={n.app}>
            <rect className="session-shape" x={-n.r} y={-n.r} width={n.r * 2} height={n.r * 2} rx={1.6} />
          </g>
        ))}
        {memories.map((n) =>
          n.actionId ? (
            <g key={n.id} ref={reg(n.id)} className="node node--memory node--action node--w-hi" data-id={n.id} data-impact={n.impact ?? "none"}>
              <rect className="action-pill" x={-18} y={-10.5} width={36} height={21} rx={4} />
              <text className="action-badge" dy="0.35em" textAnchor="middle">
                {n.badge}
              </text>
              <text className="node-label" y={11} dy="1.25em" textAnchor="middle">
                {n.label.length > 34 ? `${n.label.slice(0, 33).trimEnd()}…` : n.label}
              </text>
            </g>
          ) : (
          <g
            key={n.id}
            ref={reg(n.id)}
            className={`node node--memory${n.status === "superseded" ? " is-replaced" : ""}${n.weight >= 6 ? " node--w-hi" : ""}${n.truth ? " node--truth" : ""}`}
            data-id={n.id}
            data-kind={n.legend === n.kind ? n.kind : undefined}
            data-verdict={n.truth || n.legend === n.kind ? undefined : (n.verdict ?? "none")}
          >
            <circle className="hit" r={Math.max(n.r + 4, 9)} />
            {n.truth ? <TruthHex r={n.r} /> : n.legend === n.kind ? <Shape kind={n.kind} r={n.r} /> : <VerdictMark verdict={n.verdict ?? null} r={n.r} />}
            <text className="node-label" y={n.r} dy="1.25em" textAnchor="middle">
              {n.label.length > 40 ? `${n.label.slice(0, 39).trimEnd()}…` : n.label}
            </text>
          </g>
          ),
        )}
      </g>
      <g className="hub-labels" aria-hidden="true">
        {hubs.map((h) => (
          <g
            key={h.id}
            ref={(el) => {
              if (el) hubLabelEls.set(h.id, el);
              else hubLabelEls.delete(h.id);
            }}
            className="hub-label-g"
          >
            <text className="hub-label" y={h.r} dy="1.45em" textAnchor="middle">
              {h.label}
            </text>
          </g>
        ))}
      </g>
    </>
  );
});

/** AEO: the brand's own fact – a hexagon in ink with a ring, so it reads as "the reference" */
function TruthHex({ r }: { r: number }) {
  const a = r * 1.18;
  const h = a * 0.866;
  return <path className="shape shape--truth" d={`M0 ${-a} L${h} ${-a / 2} L${h} ${a / 2} L0 ${a} L${-h} ${a / 2} L${-h} ${-a / 2}Z`} />;
}

/** AEO verdicts: colour is a status, so each also has its own shape – circle, rounded square, cross, ring. */
function VerdictMark({ verdict, r }: { verdict: Verdict | null; r: number }) {
  if (verdict === "current") return <circle className="shape" r={r} />;
  if (verdict === "outdated") {
    const s = r * 1.72;
    return <rect className="shape" x={-s / 2} y={-s / 2} width={s} height={s} rx={s * 0.2} />;
  }
  if (verdict === "wrong") {
    const a = r * 1.05;
    const t = r * 0.42;
    // an X made of two bars
    return (
      <path
        className="shape"
        d={`M${-a} ${-a + t} L${-a + t} ${-a} L0 ${-t} L${a - t} ${-a} L${a} ${-a + t} L${t} 0 L${a} ${a - t} L${a - t} ${a} L0 ${t} L${-a + t} ${a} L${-a} ${a - t} L${-t} 0Z`}
      />
    );
  }
  return <circle className="shape shape--none" r={r * 0.85} />;
}

function Shape({ kind, r }: { kind?: Kind; r: number }) {
  if (kind === "constraint") {
    const s = r * 1.75;
    return <rect className="shape" x={-s / 2} y={-s / 2} width={s} height={s} rx={s * 0.12} transform="rotate(45)" />;
  }
  if (kind === "decision") {
    const s = r * 1.78;
    return <rect className="shape" x={-s / 2} y={-s / 2} width={s} height={s} rx={s * 0.26} />;
  }
  return <circle className="shape" r={r} />;
}
