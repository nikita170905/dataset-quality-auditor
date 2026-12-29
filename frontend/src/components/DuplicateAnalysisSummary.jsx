function DuplicateAnalysisSummary({ analysis, status }) {
  if (!analysis) {
    if (status !== "failed") return null;
    return (
      <section
        style={{
          border: "1px solid var(--border-subtle)",
          borderRadius: 12,
          padding: "1rem",
          color: "var(--text-secondary)",
        }}
      >
        Text duplicate analysis failed.
      </section>
    );
  }

  const categories = [
    ["Exact text duplicates", analysis.train?.exact_duplicates],
    ["Normalized-text duplicates", analysis.train?.normalized_text_duplicates],
    ["Embedding near-identical wording", analysis.train?.embedding_near_duplicates],
  ];
  const leakage = analysis.train_test_leakage;
  const leakageCategories = [
    ["Exact text", leakage?.exact_duplicates],
    ["Normalized text", leakage?.normalized_text_duplicates],
    ["Embedding near-identical wording", leakage?.embedding_near_duplicates],
  ];
  const count = (value) => Number(value?.pair_count ?? 0).toLocaleString();

  return (
    <section
      style={{
        border: "1px solid var(--border-subtle)",
        borderRadius: 12,
        padding: "1rem",
        background: "var(--bg-input)",
      }}
    >
      <h3 style={{ margin: "0 0 0.75rem", color: "var(--text-primary)" }}>
        Text duplicates and train/test leakage
      </h3>
      <p style={{ margin: "0 0 0.75rem", color: "var(--text-secondary)" }}>
        {Number(analysis.training_rows ?? 0).toLocaleString()} training rows checked;
        {" "}{Number(analysis.rows_removed ?? 0).toLocaleString()} rows removed.
        {" "}Embedding similarity threshold: {analysis.near_duplicate_similarity_threshold}.
      </p>
      <p style={{ margin: "0 0 0.75rem", color: "var(--text-secondary)" }}>
        Embedding matches indicate near-identical wording, not paraphrase detection.
      </p>
      <div style={{ display: "grid", gap: "0.5rem" }}>
        {categories.map(([label, result]) => (
          <div key={label} style={{ color: "var(--text-primary)" }}>
            {label}: {count(result)} pairs ({Number(result?.group_count ?? 0).toLocaleString()} groups)
          </div>
        ))}
      </div>
      {leakage ? (
        <div style={{ marginTop: "0.85rem", display: "grid", gap: "0.5rem" }}>
          <strong>Train/test matches</strong>
          {leakageCategories.map(([label, result]) => (
            <div key={label} style={{ color: "var(--text-primary)" }}>
              {label}: {count(result)} pairs
            </div>
          ))}
        </div>
      ) : (
        <p style={{ margin: "0.85rem 0 0", color: "var(--text-secondary)" }}>
          Train/test leakage check skipped; provide a test CSV or split column to enable it.
        </p>
      )}
    </section>
  );
}

export default DuplicateAnalysisSummary;
