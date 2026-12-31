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

  const pairCount = (value) => Number(value?.pair_count ?? 0);
  const categories = [
    ["Exact text duplicates", analysis.train?.exact_duplicates],
    ["Normalized-text duplicates", analysis.train?.normalized_text_duplicates],
    ["Embedding near-identical wording", analysis.train?.embedding_near_duplicates],
  ].filter(([, result]) => pairCount(result) > 0);

  const leakage = analysis.train_test_leakage;
  const leakageCategories = [
    ["Exact text", leakage?.exact_duplicates],
    ["Normalized text", leakage?.normalized_text_duplicates],
    ["Embedding near-identical wording", leakage?.embedding_near_duplicates],
  ].filter(([, result]) => pairCount(result) > 0);

  if (categories.length === 0 && leakageCategories.length === 0) {
    return null;
  }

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
      <p style={{ margin: "0 0 0.75rem", color: "var(--text-secondary)", fontSize: "0.88rem" }}>
        {Number(analysis.training_rows ?? 0).toLocaleString()} training rows checked; rows are
        never removed automatically.
      </p>
      {categories.length > 0 && (
        <div style={{ display: "grid", gap: "0.5rem" }}>
          {categories.map(([label, result]) => (
            <div key={label} style={{ color: "var(--text-primary)" }}>
              {label}: {pairCount(result).toLocaleString()} pairs (
              {Number(result?.group_count ?? 0).toLocaleString()} groups)
            </div>
          ))}
        </div>
      )}
      {leakageCategories.length > 0 && (
        <div style={{ marginTop: categories.length > 0 ? "0.85rem" : 0, display: "grid", gap: "0.5rem" }}>
          <strong>Train/test matches</strong>
          {leakageCategories.map(([label, result]) => (
            <div key={label} style={{ color: "#ef4444" }}>
              {label}: {pairCount(result).toLocaleString()} pairs
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export default DuplicateAnalysisSummary;
