const panelStyle = {
  border: "1px solid var(--border-subtle)",
  borderRadius: 14,
  padding: "1rem",
  background: "var(--bg-input)",
  display: "grid",
  gap: "0.75rem",
};

const summaryStyle = {
  cursor: "pointer",
  fontWeight: 700,
  color: "var(--text-primary)",
};

const mutedStyle = {
  margin: 0,
  color: "var(--text-secondary)",
  fontSize: "0.88rem",
};

function formatBytes(bytes) {
  const value = Number(bytes ?? 0);
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / (1024 * 1024)).toFixed(2)} MB`;
}

function formatScalar(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return Number.isInteger(value) ? value.toLocaleString() : value.toFixed(2);
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function DataProfilePanel({ profile }) {
  if (!profile || !Array.isArray(profile.columns) || profile.columns.length === 0) {
    return null;
  }

  return (
    <details style={panelStyle} aria-label="Dataset data profile">
      <summary style={summaryStyle}>
        Data profile: {Number(profile.row_count ?? 0).toLocaleString()} rows ×{" "}
        {Number(profile.column_count ?? 0).toLocaleString()} columns (
        {formatBytes(profile.memory_estimate_bytes)})
      </summary>
      <p style={mutedStyle}>
        Read-only summary computed from the uploaded dataset without modifying any rows.
      </p>
      <div
        style={{
          display: "grid",
          gap: "0.75rem",
          gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
        }}
      >
        {profile.columns.map((col) => (
          <div
            key={col.column}
            style={{
              padding: "0.9rem",
              borderRadius: 12,
              border: "1px solid var(--border-subtle)",
              background: "var(--bg-surface)",
              display: "grid",
              gap: "0.45rem",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem" }}>
              <strong style={{ color: "var(--text-primary)", overflowWrap: "anywhere" }}>
                {col.column}
              </strong>
              <span style={{ ...mutedStyle, fontSize: "0.8rem" }}>{col.inferred_type}</span>
            </div>

            <div style={mutedStyle}>
              Missing: {Number(col.missing_count ?? 0).toLocaleString()} (
              {Number(col.missing_pct ?? 0).toFixed(2)}%) · Distinct:{" "}
              {Number(col.distinct_count ?? 0).toLocaleString()} (
              {Number(col.distinct_pct ?? 0).toFixed(1)}%)
            </div>

            {col.numeric && (
              <div style={{ ...mutedStyle, fontSize: "0.84rem" }}>
                Min {formatScalar(col.numeric.min)} · Q1 {formatScalar(col.numeric.q25)} · Median{" "}
                {formatScalar(col.numeric.median)} · Mean {formatScalar(col.numeric.mean)} · Q3{" "}
                {formatScalar(col.numeric.q75)} · Max {formatScalar(col.numeric.max)}
                <br />
                Std {formatScalar(col.numeric.std)} · Zeros {col.numeric.zero_count} · Negatives{" "}
                {col.numeric.negative_count}
                {col.numeric.non_finite_count > 0
                  ? ` · Non-finite ${col.numeric.non_finite_count}`
                  : ""}
              </div>
            )}

            {col.text && (
              <div style={{ ...mutedStyle, fontSize: "0.84rem" }}>
                Length min {formatScalar(col.text.min_length)} · median{" "}
                {formatScalar(col.text.median_length)} · max {formatScalar(col.text.max_length)} ·
                Blank strings {col.text.blank_count}
              </div>
            )}

            {col.datetime && (
              <div style={{ ...mutedStyle, fontSize: "0.84rem" }}>
                Dates: {formatScalar(col.datetime.min_date)} to {formatScalar(col.datetime.max_date)}
                {col.datetime.parse_failure_count > 0
                  ? ` · Parse failures ${col.datetime.parse_failure_count}`
                  : ""}
              </div>
            )}

            {Array.isArray(col.top_values) && col.top_values.length > 0 && (
              <div style={{ ...mutedStyle, fontSize: "0.82rem", overflowWrap: "anywhere" }}>
                Top:{" "}
                {col.top_values
                  .map((item) => `${formatScalar(item.value)} (${item.count}, ${item.pct}%)`)
                  .join(" · ")}
              </div>
            )}
          </div>
        ))}
      </div>
    </details>
  );
}

export default DataProfilePanel;
