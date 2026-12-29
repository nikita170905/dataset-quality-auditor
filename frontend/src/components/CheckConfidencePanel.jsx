const formatLabel = (key) =>
  key
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());

function CheckConfidencePanel({ confidence }) {
  const entries = Object.entries(confidence ?? {});
  if (!entries.length) return null;

  return (
    <section
      style={{
        width: "100%",
        display: "grid",
        gap: "0.75rem",
      }}
      aria-label="Confidence by check"
    >
      <h3 style={{ margin: 0, color: "var(--text-primary)" }}>Check confidence</h3>
      <div
        style={{
          display: "grid",
          gap: "0.75rem",
          gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
        }}
      >
        {entries.map(([key, details]) => (
          <div
            key={key}
            style={{
              padding: "0.85rem",
              borderRadius: 12,
              border: "1px solid var(--border-subtle)",
              background: "var(--bg-input)",
              color: "var(--text-primary)",
            }}
          >
            <strong>{formatLabel(key)}</strong>
            <div style={{ marginTop: "0.35rem", fontSize: "0.85rem" }}>
              Confidence: {details.level}
              {details.sample_rows != null && details.total_rows != null && (
                <> · {Number(details.sample_rows).toLocaleString()} / {Number(details.total_rows).toLocaleString()} rows</>
              )}
              {details.sample_coverage != null && (
                <> ({(Number(details.sample_coverage) * 100).toFixed(1)}% coverage)</>
              )}
              {details.class_count != null && <> · {details.class_count} classes</>}
            </div>
            <p style={{ margin: "0.4rem 0 0", color: "var(--text-secondary)", fontSize: "0.85rem" }}>
              {details.reason}
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}

export default CheckConfidencePanel;
