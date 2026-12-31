import { useState } from "react";
import { downloadCleanedPreview, previewFixes } from "../services/api";

const panelStyle = {
  border: "1px solid var(--border-subtle)",
  borderRadius: 14,
  padding: "1rem",
  background: "var(--bg-input)",
  display: "grid",
  gap: "0.85rem",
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

const buttonStyle = {
  border: "none",
  borderRadius: 10,
  padding: "0.65rem 1rem",
  background: "var(--text-primary)",
  color: "var(--bg-app)",
  fontWeight: 700,
  cursor: "pointer",
};

const secondaryButtonStyle = {
  ...buttonStyle,
  background: "transparent",
  color: "var(--text-primary)",
  border: "1px solid var(--border-color)",
};

function formatCell(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function FixPreviewPanel({ fileId, labelColumn = null }) {
  const [dropDuplicates, setDropDuplicates] = useState(true);
  const [trimWhitespace, setTrimWhitespace] = useState(true);
  const [fillStrategy, setFillStrategy] = useState("none");
  const [dropMissingRows, setDropMissingRows] = useState(false);
  const [dropHighMissingCols, setDropHighMissingCols] = useState(false);
  const [missingThreshold, setMissingThreshold] = useState(40);
  const [loading, setLoading] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState("");
  const [preview, setPreview] = useState(null);

  if (!fileId) return null;

  const buildOperations = () => {
    const ops = [];
    if (trimWhitespace) {
      ops.push({ operation: "trim_whitespace", empty_to_null: true });
    }
    if (dropDuplicates) {
      ops.push({ operation: "drop_duplicates" });
    }
    if (dropHighMissingCols) {
      ops.push({
        operation: "drop_columns",
        missing_threshold_pct: Number(missingThreshold),
      });
    }
    if (fillStrategy === "median" || fillStrategy === "mode") {
      ops.push({ operation: "fill_missing", strategy: fillStrategy });
    }
    if (dropMissingRows) {
      ops.push({ operation: "drop_missing_rows" });
    }
    return ops;
  };

  const handlePreview = async () => {
    const operations = buildOperations();
    if (operations.length === 0) {
      setError("Select at least one fix operation to preview.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const response = await previewFixes(fileId, operations, labelColumn);
      setPreview(response);
    } catch (err) {
      setError(err?.response?.data?.detail || err?.message || "Failed to preview fixes.");
    } finally {
      setLoading(false);
    }
  };

  const handleDownload = async () => {
    const operations = buildOperations();
    if (operations.length === 0) {
      setError("Select at least one fix operation to export.");
      return;
    }
    setError("");
    setDownloading(true);
    try {
      await downloadCleanedPreview(fileId, operations, labelColumn);
    } catch (err) {
      setError(err?.response?.data?.detail || err?.message || "Failed to export cleaned CSV.");
    } finally {
      setDownloading(false);
    }
  };

  return (
    <details style={panelStyle} aria-label="Read-only fix preview">
      <summary style={summaryStyle}>
        Fix preview (read-only — never modifies original file)
      </summary>
      <p style={mutedStyle}>
        Simulate safe cleanup steps on a temporary copy and inspect before/after metrics.
        Your original uploaded CSV is never changed.
      </p>

      <div style={{ display: "grid", gap: "0.6rem" }}>
        <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.9rem" }}>
          <input
            type="checkbox"
            checked={trimWhitespace}
            onChange={(event) => setTrimWhitespace(event.target.checked)}
          />
          Trim whitespace and convert blank strings to missing
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.9rem" }}>
          <input
            type="checkbox"
            checked={dropDuplicates}
            onChange={(event) => setDropDuplicates(event.target.checked)}
          />
          Drop ID-aware duplicate rows (keep first occurrence)
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.9rem" }}>
          <input
            type="checkbox"
            checked={dropHighMissingCols}
            onChange={(event) => setDropHighMissingCols(event.target.checked)}
          />
          Drop non-label columns above
          <input
            type="number"
            min="0"
            max="100"
            value={missingThreshold}
            onChange={(event) => setMissingThreshold(event.target.value)}
            disabled={!dropHighMissingCols}
            style={{
              width: 68,
              padding: "0.25rem 0.4rem",
              borderRadius: 6,
              border: "1px solid var(--border-color)",
              background: "var(--bg-surface)",
              color: "var(--text-primary)",
            }}
            aria-label="Missing column threshold percent"
          />
          % missing
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.9rem" }}>
          Fill missing values:
          <select
            value={fillStrategy}
            onChange={(event) => setFillStrategy(event.target.value)}
            style={{
              padding: "0.3rem 0.5rem",
              borderRadius: 6,
              border: "1px solid var(--border-color)",
              background: "var(--bg-surface)",
              color: "var(--text-primary)",
            }}
            aria-label="Missing value fill strategy"
          >
            <option value="none">Do not fill</option>
            <option value="median">Median (numeric columns)</option>
            <option value="mode">Mode (most frequent value)</option>
          </select>
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.9rem" }}>
          <input
            type="checkbox"
            checked={dropMissingRows}
            onChange={(event) => setDropMissingRows(event.target.checked)}
          />
          Drop rows that still contain missing values
        </label>
      </div>

      <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
        <button type="button" style={buttonStyle} onClick={handlePreview} disabled={loading}>
          {loading ? "Generating preview..." : "Preview Fixes"}
        </button>
        <button
          type="button"
          style={secondaryButtonStyle}
          onClick={handleDownload}
          disabled={downloading}
        >
          {downloading ? "Preparing CSV..." : "Download Cleaned Copy (CSV)"}
        </button>
      </div>

      {error && (
        <p style={{ margin: 0, color: "#ef4444", fontSize: "0.9rem" }} role="alert">
          {error}
        </p>
      )}

      {preview && (
        <div style={{ display: "grid", gap: "0.85rem" }}>
          <p style={{ ...mutedStyle, color: "var(--text-primary)" }}>
            Original modified: <strong>{preview.original_modified ? "Yes" : "No"}</strong> · Rows
            removed: <strong>{preview.rows_removed_total}</strong> · Columns removed:{" "}
            <strong>{preview.columns_removed_total}</strong> · Cells changed:{" "}
            <strong>{preview.cells_changed_total}</strong>
          </p>

          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse" }}>
              <thead>
                <tr>
                  {["Metric", "Before", "After"].map((heading) => (
                    <th
                      key={heading}
                      style={{
                        padding: "0.55rem",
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
                {[
                  ["Rows", preview.before.row_count, preview.after.row_count],
                  ["Columns", preview.before.column_count, preview.after.column_count],
                  ["Duplicates", preview.before.duplicate_count, preview.after.duplicate_count],
                  [
                    "Avg missing %",
                    `${Number(preview.before.avg_missing_pct).toFixed(2)}%`,
                    `${Number(preview.after.avg_missing_pct).toFixed(2)}%`,
                  ],
                  ...(preview.before.imbalance_ratio != null
                    ? [
                        [
                          "Imbalance ratio",
                          preview.before.imbalance_ratio,
                          preview.after.imbalance_ratio,
                        ],
                      ]
                    : []),
                ].map(([label, beforeVal, afterVal]) => (
                  <tr key={label}>
                    <td style={{ padding: "0.55rem", borderBottom: "1px solid var(--border-subtle)" }}>
                      {label}
                    </td>
                    <td style={{ padding: "0.55rem", borderBottom: "1px solid var(--border-subtle)" }}>
                      {beforeVal}
                    </td>
                    <td style={{ padding: "0.55rem", borderBottom: "1px solid var(--border-subtle)" }}>
                      {afterVal}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ display: "grid", gap: "0.4rem" }}>
            <strong style={{ fontSize: "0.9rem" }}>Applied steps (preview copy only)</strong>
            {preview.applied_operations.map((item, index) => (
              <p key={`${item.operation}-${index}`} style={mutedStyle}>
                • {item.description}
              </p>
            ))}
          </div>

          {Array.isArray(preview.preview_rows) && preview.preview_rows.length > 0 && (
            <div style={{ overflowX: "auto" }}>
              <p style={{ ...mutedStyle, marginBottom: "0.4rem" }}>
                Sample rows from cleaned preview (first {preview.preview_rows.length}):
              </p>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.84rem" }}>
                <thead>
                  <tr>
                    {preview.preview_columns.map((column) => (
                      <th
                        key={column}
                        style={{
                          padding: "0.5rem",
                          textAlign: "left",
                          color: "var(--text-secondary)",
                          borderBottom: "1px solid var(--border-subtle)",
                        }}
                      >
                        {column}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.preview_rows.map((row, rowIndex) => (
                    <tr key={rowIndex}>
                      {preview.preview_columns.map((column) => (
                        <td
                          key={column}
                          style={{
                            padding: "0.5rem",
                            borderBottom: "1px solid var(--border-subtle)",
                            maxWidth: 240,
                            overflowWrap: "anywhere",
                          }}
                        >
                          {formatCell(row[column])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </details>
  );
}

export default FixPreviewPanel;
