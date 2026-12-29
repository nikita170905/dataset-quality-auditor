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

function displayValue(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function OutlierTable({ title, group }) {
  const examples = group?.examples ?? [];

  return (
    <div style={panelStyle}>
      <h4 style={{ margin: 0, color: "var(--text-primary)" }}>
        {title}: {Number(group?.count ?? 0).toLocaleString()}
      </h4>
      <p style={mutedStyle}>{group?.method ?? "No method details available."}</p>
      {examples.length === 0 ? (
        <p style={mutedStyle}>No {title.toLowerCase()} flagged for review.</p>
      ) : (
        <div style={{ overflowX: "auto" }}>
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
    </div>
  );
}

function SchemaAndOutlierSummary({ schemaValidation, outliers }) {
  if (!schemaValidation && !outliers) return null;

  const errors = schemaValidation?.errors ?? [];
  const suggestions = schemaValidation?.suggestions ?? [];

  return (
    <section
      aria-label="Schema validation and outlier review"
      style={{ display: "grid", gap: "1rem", marginTop: "1.5rem" }}
    >
      <div style={panelStyle}>
        <div>
          <h3 style={{ margin: 0, color: "var(--text-primary)" }}>Schema validation</h3>
          <p style={{ ...mutedStyle, marginTop: "0.45rem" }}>
            {Number(schemaValidation?.error_count ?? 0).toLocaleString()} confirmed-rule
            violations. Inferred patterns below are suggestions only; rows are not changed.
          </p>
        </div>
        {errors.length > 0 && (
          <div style={{ display: "grid", gap: "0.5rem" }}>
            {errors.map((error, index) => (
              <div key={`${error.column}-${error.rule}-${error.row_index}-${index}`} style={panelStyle}>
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
          <p style={mutedStyle}>The API response contains a bounded sample of validation errors.</p>
        )}
        {suggestions.length > 0 && (
          <div style={{ display: "grid", gap: "0.5rem" }}>
            <h4 style={{ margin: 0, color: "var(--text-primary)" }}>Inferred suggestions</h4>
            {suggestions.map((suggestion) => (
              <div key={suggestion.column} style={panelStyle}>
                <strong style={{ color: "var(--text-primary)" }}>
                  {suggestion.column}: {suggestion.data_type}
                </strong>
                <span style={mutedStyle}>
                  Observed range: {displayValue(suggestion.minimum)} to {displayValue(suggestion.maximum)}
                </span>
                {suggestion.allowed_values && (
                  <span style={mutedStyle}>
                    Observed values: {suggestion.allowed_values.map(displayValue).join(", ")}
                  </span>
                )}
                <span style={mutedStyle}>
                  Column appeared {suggestion.suggested_required ? "complete" : "nullable"} in this file.
                  Confirm rules explicitly with the API `schema_rules` field to report violations.
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      <div style={{ display: "grid", gap: "1rem" }}>
        <h3 style={{ margin: 0, color: "var(--text-primary)" }}>Outliers for review</h3>
        <p style={mutedStyle}>Review flags only; no rows are deleted or modified.</p>
        <OutlierTable title="Numeric outliers" group={outliers?.numeric} />
        <OutlierTable title="Text-length outliers" group={outliers?.text} />
      </div>
    </section>
  );
}

export default SchemaAndOutlierSummary;
