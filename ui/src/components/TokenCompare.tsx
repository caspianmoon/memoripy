import { NumberTicker } from "../vendor/affectui/number-ticker";
import { fmtInt } from "../lib/format";

/**
 * Pack vs baseline: what an agent gets from Memoripy compared with reading the raw history.
 * One measure, two bars on one scale; the pack is the highlighted mark, the baseline recedes.
 */
export function TokenCompare({
  pack,
  baseline,
  baselineLabel,
  eyebrow = "Context handed to the agent",
  rawNoun = "raw history",
}: {
  pack: number;
  baseline: number;
  baselineLabel: string;
  eyebrow?: string;
  rawNoun?: string;
}) {
  if (!(baseline > pack)) {
    // Nothing to compare against yet (no sessions read, or a tiny history)
    return (
      <section className="tokens" aria-label="Context size">
        <div className="tokens__hero">
          <div>
            <p className="tokens__eyebrow">{eyebrow}</p>
            <p className="tokens__big">
              {fmtInt(pack)}
              <span className="tokens__unit"> tokens</span>
            </p>
          </div>
        </div>
        <p className="muted tokens__none">
          {baseline > 0
            ? `${baselineLabel}: ${fmtInt(baseline)} tokens. The comparison means more once there is more history.`
            : `Once there is ${rawNoun} to compare, this shows how much smaller the pack is.`}
        </p>
      </section>
    );
  }
  const safeBase = Math.max(baseline, pack, 1);
  const ratio = baseline > 0 ? baseline / Math.max(pack, 1) : 0;
  const saved = baseline > 0 ? Math.max(0, (1 - pack / baseline) * 100) : 0;
  const packPct = Math.max(0.35, (pack / safeBase) * 100);
  // Never round up to a fake 100%: 99.95 shows two decimals
  const decimals = saved >= 99.5 ? 2 : 1;
  const digits = 10 ** decimals;
  return (
    <section className="tokens" aria-label="Context size compared with the raw history">
      <div className="tokens__hero">
        <div>
          <p className="tokens__eyebrow">{eyebrow}</p>
          <p className="tokens__big">
            <NumberTicker value={Math.floor(saved * digits) / digits} format={{ maximumFractionDigits: decimals, minimumFractionDigits: decimals }} />
            <span className="tokens__unit">% smaller</span>
          </p>
        </div>
        {ratio >= 2 && (
          <p className="tokens__ratio">
            <strong>{ratio >= 100 ? fmtInt(ratio) : ratio.toFixed(ratio < 10 ? 1 : 0)}×</strong> fewer tokens
          </p>
        )}
      </div>
      <div className="tokens__rows">
        <div className="tokens__row">
          <div className="tokens__label">
            <span>Memoripy pack</span>
            <span className="tokens__num">{fmtInt(pack)} tokens</span>
          </div>
          <div className="tokens__track">
            <div className="tokens__bar tokens__bar--pack" style={{ width: `${packPct}%` }} />
          </div>
        </div>
        <div className="tokens__row">
          <div className="tokens__label">
            <span title={baselineLabel}>{baselineLabel}</span>
            <span className="tokens__num">{fmtInt(baseline)} tokens</span>
          </div>
          <div className="tokens__track">
            <div className="tokens__bar tokens__bar--base" style={{ width: "100%" }} />
          </div>
        </div>
      </div>
      <TokenGrid pack={pack} baseline={safeBase} rawNoun={rawNoun} />
    </section>
  );
}

/** A 40×8 grid of cells, each a slice of the baseline; the lit cells are the pack's share. */
function TokenGrid({ pack, baseline, rawNoun }: { pack: number; baseline: number; rawNoun: string }) {
  const cells = 320;
  const lit = Math.max(1, Math.round((pack / baseline) * cells));
  return (
    <div className="tokens__grid" aria-hidden="true">
      {Array.from({ length: cells }, (_, i) => (
        <span key={i} className={i < lit ? "is-lit" : undefined} style={{ animationDelay: `${Math.min(i, 120) * 6}ms` }} />
      ))}
      <p className="tokens__gridnote">
        Each square is {fmtInt(Math.round(baseline / cells))} tokens of {rawNoun}; the lit {lit === 1 ? "square is" : `${lit} squares are`} the pack.
      </p>
    </div>
  );
}
