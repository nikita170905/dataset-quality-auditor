const styles = {
  card: {
    border: "1px solid var(--border-subtle)",
    borderRadius: 8,
    padding: "1.75rem",
    background: "var(--bg-surface)",
    transition: "transform 0.2s ease, border-color 0.2s ease",
  },
  workflowRow: {
    display: "grid",
    gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
    gap: "0.85rem",
    marginBottom: "1.5rem",
  },
  workflowTab: {
    padding: "0.95rem 1rem",
    borderRadius: 6,
    border: "1px solid var(--border-color)",
    background: "var(--bg-app)",
    color: "var(--text-primary)",
    fontWeight: 700,
    letterSpacing: "0.01em",
    cursor: "pointer",
    transition:
      "transform 0.2s ease, border-color 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease",
  },
  workflowTabActive: {
    background: "var(--text-primary)",
    border: "1px solid var(--text-primary)",
    color: "#000000",
  },
  formGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
    gap: "1rem",
    alignItems: "end",
  },
  input: {
    padding: "0.85rem 1rem",
    borderRadius: 12,
    border: "1px solid var(--border-color)",
    background: "var(--bg-app)",
    color: "var(--text-primary)",
    fontSize: "1rem",
    outline: "none",
    width: "100%",
    boxSizing: "border-box",
    transition: "border-color 0.2s ease, box-shadow 0.2s ease",
  },
  button: {
    minHeight: 44,
    padding: "0 1.25rem",
    borderRadius: 6,
    border: "none",
    background: "var(--text-primary)",
    color: "#000000",
    fontWeight: 600,
    cursor: "pointer",
    transition: "background-color 0.2s ease, transform 0.2s ease",
  },
  buttonDisabled: {
    background: "var(--border-color)",
    color: "var(--text-secondary)",
    cursor: "not-allowed",
    opacity: 0.65,
  },
  hint: {
    marginTop: "1rem",
    color: "var(--text-secondary)",
    fontSize: "0.875rem",
  },
  field: {
    display: "flex",
    flexDirection: "column",
    gap: "0.5rem",
  },
  fieldLabel: {
    color: "var(--text-primary)",
    fontWeight: 600,
    fontSize: "0.9rem",
  },
  optionalBadge: {
    marginLeft: "0.45rem",
    padding: "0.1rem 0.45rem",
    borderRadius: 999,
    border: "1px solid var(--border-color)",
    color: "var(--text-secondary)",
    fontSize: "0.72rem",
    fontWeight: 500,
  },
};

function AuditForm({
  handleAudit,
  auditLoading,
  auditMode,
  setAuditMode,
  projectIntent,
  setProjectIntent,
  schemaRulesJson = "",
  setSchemaRulesJson,
  columns = [],
  labelColumn = "",
  setLabelColumn,
  textColumn = "",
  setTextColumn,
  testFileId = "",
  testFileName = "",
  testColumns = [],
  testTextColumn = "",
  setTestTextColumn,
  handleTestUpload,
  clearTestFile,
  testUploadLoading = false,
  splitColumn = "",
  setSplitColumn,
  trainSplitValue = "train",
  setTrainSplitValue,
  testSplitValue = "test",
  setTestSplitValue,
}) {
  const isTextMode = auditMode === "text";
  const isDisabled = auditLoading || testUploadLoading;

  const onSubmit = (event) => {
    event.preventDefault();
    if (isDisabled) return;
    handleAudit(projectIntent.trim(), {
      testFileId,
      testTextColumn,
      splitColumn,
      trainSplitValue,
      testSplitValue,
    });
  };

  const getButtonLabel = () => {
    if (auditLoading) return "Running audit...";
    if (auditMode === "full") return "Run Full Dataset Audit";
    if (isTextMode) return "Run Text NLP Audit";
    return "Run Tabular Audit";
  };

  return (
    <div style={styles.card}>
      <h3
        style={{ marginTop: 0, marginBottom: "1rem", color: "var(--text-primary)" }}
      >
        Run dataset audit
      </h3>

      {/* Audit mode selector */}
      <div style={styles.workflowRow}>
        {[
          { key: "tabular", label: "Tabular Auditor" },
          { key: "text", label: "Text NLP Auditor" },
          { key: "full", label: "Full Dataset Audit" },
        ].map(({ key, label }) => (
          <button
            key={key}
            type="button"
            onClick={() => setAuditMode(key)}
            style={{
              ...styles.workflowTab,
              ...(auditMode === key ? styles.workflowTabActive : {}),
            }}
            aria-pressed={auditMode === key}
          >
            {label}
          </button>
        ))}
      </div>

      <form onSubmit={onSubmit}>
        <div style={styles.formGrid}>
          {columns.length > 0 && setLabelColumn && (
            <>
              <label style={styles.field}>
                <span style={styles.fieldLabel}>Label column (what to predict)</span>
                <select value={labelColumn} onChange={(e) => setLabelColumn(e.target.value)}
                        style={styles.input} aria-label="Label column">
                  <option value="">Select a column...</option>
                  {columns.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </label>
              <label style={styles.field}>
                <span style={styles.fieldLabel}>Text column (optional)</span>
                <select value={textColumn} onChange={(e) => setTextColumn(e.target.value)}
                        style={styles.input} aria-label="Text column">
                  <option value="">None - build text from all columns</option>
                  {columns.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </label>
            </>
          )}

          {/* Project intent — always optional. Fed to the backend domain
              relevance check, which compares the stated goal against the
              semantics of the text column. */}
          <label style={styles.field}>
            <span style={styles.fieldLabel}>
              Project Intent (What are you building?)
              <span style={styles.optionalBadge} aria-label="optional">
                optional
              </span>
            </span>
            <input
              type="text"
              value={projectIntent}
              onChange={(e) => setProjectIntent(e.target.value)}
              placeholder='e.g., "Predicting financial fraud" or "Sentiment analysis on movie reviews"'
              style={styles.input}
              aria-label="Project intent"
              autoComplete="off"
            />
          </label>

          <details
            style={{
              gridColumn: "1 / -1",
              border: "1px solid var(--border-subtle)",
              borderRadius: 12,
              padding: "0.85rem 1rem",
              background: "var(--bg-app)",
            }}
          >
            <summary
              style={{
                cursor: "pointer",
                fontWeight: 700,
                color: "var(--text-primary)",
                fontSize: "0.92rem",
              }}
            >
              Advanced
            </summary>
            <div style={{ display: "grid", gap: "1rem", marginTop: "0.9rem" }}>
              {auditMode !== "text" && setSchemaRulesJson && (
                <label style={styles.field}>
                  <span style={styles.fieldLabel}>Confirmed schema rules (optional JSON)</span>
                  <textarea
                    value={schemaRulesJson}
                    onChange={(event) => setSchemaRulesJson(event.target.value)}
                    placeholder={'{"age":{"data_type":"integer","minimum":0,"maximum":120}}'}
                    style={{ ...styles.input, minHeight: 100, resize: "vertical" }}
                    aria-label="Confirmed schema rules JSON"
                    spellCheck="false"
                  />
                  <span style={styles.hint}>
                    Only rules you enter here are treated as confirmed validation constraints.
                  </span>
                </label>
              )}

              {auditMode !== "tabular" && (
                <div style={styles.field}>
                  <span style={styles.fieldLabel}>Optional train/test leakage check</span>
                  <p style={{ ...styles.hint, margin: 0 }}>
                    Choose a separate test CSV or identify train/test rows with a split column.
                    Checks only report matches; they never remove rows.
                  </p>
                  <label style={styles.field}>
                    <span style={styles.fieldLabel}>Test CSV (optional)</span>
                    <input
                      type="file"
                      accept=".csv"
                      style={styles.input}
                      onChange={(event) => {
                        const file = event.target.files?.[0];
                        if (file) handleTestUpload(file);
                        event.target.value = "";
                      }}
                      disabled={testUploadLoading || auditLoading}
                    />
                  </label>
                  {testFileId ? (
                    <div style={styles.formGrid}>
                      <label style={styles.field}>
                        <span style={styles.fieldLabel}>
                          {testFileName || "Test dataset"} uploaded
                        </span>
                        <select
                          value={testTextColumn}
                          onChange={(event) => setTestTextColumn(event.target.value)}
                          style={styles.input}
                          aria-label="Test text column"
                        >
                          <option value="">Use the training text column name</option>
                          {testColumns.map((column) => (
                            <option key={column} value={column}>{column}</option>
                          ))}
                        </select>
                      </label>
                      <button
                        type="button"
                        style={styles.button}
                        onClick={clearTestFile}
                        disabled={auditLoading}
                      >
                        Clear test file
                      </button>
                    </div>
                  ) : (
                    <div style={styles.formGrid}>
                      <label style={styles.field}>
                        <span style={styles.fieldLabel}>Split column (optional)</span>
                        <select
                          value={splitColumn}
                          onChange={(event) => setSplitColumn(event.target.value)}
                          style={styles.input}
                          aria-label="Train/test split column"
                        >
                          <option value="">No split column</option>
                          {columns.map((column) => (
                            <option key={column} value={column}>{column}</option>
                          ))}
                        </select>
                      </label>
                      {splitColumn && (
                        <>
                          <label style={styles.field}>
                            <span style={styles.fieldLabel}>Train split value</span>
                            <input
                              value={trainSplitValue}
                              onChange={(event) => setTrainSplitValue(event.target.value)}
                              style={styles.input}
                            />
                          </label>
                          <label style={styles.field}>
                            <span style={styles.fieldLabel}>Test split value</span>
                            <input
                              value={testSplitValue}
                              onChange={(event) => setTestSplitValue(event.target.value)}
                              style={styles.input}
                            />
                          </label>
                        </>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </details>

          {/* Submit button */}
          <button
            type="submit"
            style={{
              ...styles.button,
              ...(isDisabled ? styles.buttonDisabled : {}),
              minWidth: 180,
            }}
            disabled={isDisabled}
            aria-disabled={isDisabled}
          >
            {getButtonLabel()}
          </button>
        </div>
      </form>

    </div>
  );
}

export default AuditForm;