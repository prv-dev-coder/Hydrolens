interface LimitationsNoticeProps {
  syntheticMode: boolean;
}

export function LimitationsNotice({ syntheticMode }: LimitationsNoticeProps) {
  return (
    <aside className="limitations-card" aria-labelledby="limitations-heading">
      <h2 id="limitations-heading">Scientific Scope &amp; Limitations</h2>
      <ul>
        <li>
          {syntheticMode
            ? "Values are arbitrary synthetic index units, not measurements or calibrated depths."
            : "Units are unverified source units (never labelled mbgl)."}
        </li>
        <li>Reliability tiers are heuristic indicators, not probabilities.</li>
        <li>Estimates are regional neighborhood indicators, not exact site depth.</li>
        <li>
          This system does not detect underground water or predict borewell
          success or yield.
        </li>
      </ul>
    </aside>
  );
}
