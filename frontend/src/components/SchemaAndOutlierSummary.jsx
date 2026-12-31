const panelStyle = {
  border: "1px solid var(--border-subtle)",
  borderRadius: 14,
  padding: "1rem",
  background: "var(--bg-input)",
  display: "grid",
  gap: "0.75rem",
};

const mutedStyle = {
  margin: 0,
  color: "var(--text-secondary)",
  fontSize: "0.9rem",
};

const summaryStyle = {
  cursor: "pointer",
  fontWeight: 700,
  color: "var(--text-primary)",
};

const warningStyle = {
  ...panelStyle,
  border: "1px solid rgba(245, 158, 11, 0.35)",
  borderLeft: "4px solid #f59e0b",
  background: "rgba(245, 158, 11, 0.12)",
};

const scrollableListStyle = {
  display: "grid",
  gap: "0.5rem",
  maxHeight: 320,
  overflowY: "auto",
  paddingRight: "0.25rem",
};

function displayValue(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function OutlierTable({ title, group }) {
  const examples = group?.examples ?? [];
  const count = Number(group?.count ?? 0);
  if (count === 0) return null;

  return (
    <details style={panelStyle}>
      <summary style={summaryStyle}>
        {title}: {count.toLocaleString()}
      </summary>
      <p style={mutedStyle}>{group?.method ?? "No method details available."}</p>
      {examples.length > 0 && (
        <div style={{ overflowX: "auto", maxHeight: 360, overflowY: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                {["Column", "Row", "Value", "Reason"].map((heading) => (
                  <th
                    key={heading}
                    style={{
                      padding: "0.65rem",
                      textAlign: "left",
                      color: "var(--text-secondary)",
                      borderBottom: "1px solid var(--border-subtle)",
                    }}
                  >
                    {heading}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {examples.map((example, index) => (
                <tr key={`${example.column}-${example.row_index}-${index}`}>
                  <td style={{ padding: "0.65rem", color: "var(--text-primary)" }}>
                    {example.column}
                  </td>
                  <td style={{ padding: "0.65rem", color: "var(--text-primary)" }}>
                    {example.row_index}
                  </td>
                  <td
                    style={{
                      padding: "0.65rem",
                      color: "var(--text-primary)",
                      maxWidth: 360,
                      overflowWrap: "anywhere",
                    }}
                  >
                    {displayValue(example.value)}
                    {example.value_truncated ? "…" : ""}
                  </td>
                  <td style={{ padding: "0.65rem", color: "var(--text-secondary)" }}>
                    {example.reason}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {group?.examples_truncated && (
        <p style={mutedStyle}>Showing a bounded sample; the count includes all flagged rows.</p>
      )}
    </details>
  );
}

function SchemaAndOutlierSummary({ schemaValidation, outliers }) {
  const errors = schemaValidation?.errors ?? [];
  const warnings = schemaValidation?.warnings ?? [];
  const errorCount = Number(schemaValidation?.error_count ?? errors.length);
  const warningCount = Number(schemaValidation?.warning_count ?? warnings.length);
  const hasSchemaRules =
    Number(schemaValidation?.confirmed_rule_count ?? 0) > 0 ||
    errorCount > 0 ||
    warningCount > 0;

  const numericCount = Number(outliers?.numeric?.count ?? 0);
  const textCount = Number(outliers?.text?.count ?? 0);
  const hasOutliers = numericCount > 0 || textCount > 0;

  if (!hasSchemaRules && !hasOutliers) return null;

  return (
    <section
      aria-label="Schema validation and outlier review"
      style={{ display: "grid", gap: "1rem", marginTop: "1rem" }}
    >
      {hasSchemaRules && (
        <details style={panelStyle}>
          <summary style={summaryStyle}>
            Schema validation: {errorCount.toLocaleString()} violation
            {errorCount === 1 ? "" : "s"}
            {warningCount > 0
              ? ` · ${warningCount.toLocaleString()} warning${warningCount === 1 ? "" : "s"}`
              : ""}
          </summary>
          {errors.length === 0 && warnings.length === 0 ? (
            <p style={mutedStyle}>All confirmed schema rules passed.</p>
          ) : (
            <div style={scrollableListStyle}>
              {warnings.map((warning, index) => (
                <div key={`${warning.column}-${warning.rule}-${index}`} style={warningStyle} role="alert">
                  <strong style={{ color: "var(--text-primary)" }}>
                    {warning.column} · column not found
                  </strong>
                  <span style={mutedStyle}>{warning.message}</span>
                </div>
              ))}
              {errors.map((error, index) => (
                <div
                  key={`${error.column}-${error.rule}-${error.row_index}-${index}`}
                  style={panelStyle}
                >
                  <strong style={{ color: "var(--text-primary)" }}>
                    {error.column} · {error.rule}
                    {error.row_index == null ? "" : ` · row ${error.row_index}`}
                  </strong>
                  <span style={mutedStyle}>{error.message}</span>
                  <span style={mutedStyle}>
                    Expected {error.expected}; found {displayValue(error.actual)}.
                  </span>
                </div>
              ))}
            </div>
          )}
          {schemaValidation?.errors_truncated && (
            <p style={mutedStyle}>Showing a bounded sample of validation errors.</p>
          )}
        </details>
      )}

      {hasOutliers && (
        <div style={{ display: "grid", gap: "0.75rem" }}>
          <h3 style={{ margin: 0, color: "var(--text-primary)" }}>Outliers for review</h3>
          <p style={mutedStyle}>Review flags only; no rows are deleted or modified.</p>
          <OutlierTable title="Numeric outliers" group={outliers?.numeric} />
          <OutlierTable title="Text-length outliers" group={outliers?.text} />
        </div>
      )}
    </section>
  );
}

export default SchemaAndOutlierSummary;
