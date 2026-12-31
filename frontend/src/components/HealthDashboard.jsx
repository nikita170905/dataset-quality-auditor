import { PieChart, Pie, Cell } from "recharts";
import DatasetChat from "./DatasetChat";
import DuplicateAnalysisSummary from "./DuplicateAnalysisSummary";
import SchemaAndOutlierSummary from "./SchemaAndOutlierSummary";
import DataProfilePanel from "./DataProfilePanel";
import FixPreviewPanel from "./FixPreviewPanel";

const statusColors = {
  excellent: "var(--color-green, #22c55e)",
  strong: "var(--text-primary)",
  warning: "#f59e0b",
  critical: "#ef4444",
};

const cardStyles = {
  wrapper: {
    borderRadius: 24,
    backgroundColor: "var(--bg-surface)",
    border: "1px solid var(--border-subtle)",
    padding: "1.75rem",
    display: "flex",
    flexDirection: "column",
    gap: "1.5rem",
    color: "var(--text-primary)",
  },
  grid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
    gap: "16px",
    width: "100%",
  },
  metricCard: {
    borderRadius: 18,
    padding: "1rem",
    backgroundColor: "var(--bg-input)",
    border: "1px solid var(--border-subtle)",
    display: "flex",
    flexDirection: "column",
    gap: "0.75rem",
  },
  label: {
    margin: 0,
    color: "var(--text-secondary)",
    fontSize: "12px",
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
  },
  statusText: {
    fontSize: "11px",
    fontWeight: 600,
    display: "block",
    marginTop: "4px",
  },
  value: {
    margin: 0,
    color: "var(--text-primary)",
    fontSize: "1.05rem",
    fontWeight: 700,
    lineHeight: 1.3,
  },
  smallScore: {
    margin: 0,
    color: "var(--text-secondary)",
    fontSize: "0.78rem",
    fontWeight: 600,
  },
  cardWarning: {
    margin: 0,
    color: "#f59e0b",
    fontSize: "0.76rem",
    fontWeight: 600,
    lineHeight: 1.3,
  },
  progressOuter: {
    height: 8,
    borderRadius: 999,
    backgroundColor: "var(--border-subtle)",
    overflow: "hidden",
  },
  progressInner: (score) => ({
    width: `${score}%`,
    height: "100%",
    borderRadius: 999,
    backgroundColor:
      score > 80 ? statusColors.excellent : score > 60 ? statusColors.warning : statusColors.critical,
    transition: "width 0.35s ease",
  }),
  sectionTitle: {
    margin: 0,
    fontSize: "1.1rem",
    fontWeight: 700,
    color: "var(--text-primary)",
  },
  issueCard: {
    borderRadius: 18,
    padding: "1rem",
    border: "1px solid var(--border-subtle)",
    backgroundColor: "var(--bg-input)",
    display: "flex",
    flexDirection: "column",
    gap: "0.75rem",
  },
  issueHeader: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: "0.75rem",
  },
  badge: {
    padding: "0.35rem 0.75rem",
    borderRadius: 999,
    fontSize: "0.75rem",
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.04em",
  },
  jsonCard: {
    borderRadius: 18,
    backgroundColor: "var(--bg-input)",
    border: "1px solid var(--border-subtle)",
    padding: "1rem",
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    flexWrap: "wrap",
    gap: "1rem",
  },
  downloadButton: {
    backgroundColor: "var(--text-primary)",
    color: "#000000",
    border: "none",
    borderRadius: 12,
    padding: "0.85rem 1.2rem",
    cursor: "pointer",
    fontWeight: 700,
  },
  domainAlert: {
    borderRadius: 18,
    padding: "1rem 1.25rem",
    backgroundColor: "rgba(245, 158, 11, 0.12)",
    borderLeft: "4px solid #f59e0b",
    border: "1px solid rgba(245, 158, 11, 0.35)",
    borderLeftWidth: "4px",
    color: "var(--text-primary)",
    fontSize: "0.95rem",
    lineHeight: 1.5,
    display: "flex",
    alignItems: "flex-start",
    gap: "0.6rem",
  },
  domainAlertIcon: {
    fontSize: "1.1rem",
    lineHeight: 1.4,
  },
  intentLine: {
    margin: 0,
    color: "var(--text-secondary)",
    fontSize: "0.8rem",
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
  },
};

const badgeStyles = {
  CRITICAL: {
    backgroundColor: "rgba(239, 68, 68, 0.14)",
    borderLeft: "4px solid #ef4444",
  },
  WARNING: {
    backgroundColor: "rgba(245, 158, 11, 0.12)",
    borderLeft: "4px solid #f59e0b",
  },
  INFO: {
    backgroundColor: "rgba(59, 130, 246, 0.12)",
    borderLeft: "4px solid #3b82f6",
  },
};

function selectRingColor(score) {
  if (score >= 90) return statusColors.excellent;
  if (score >= 75) return statusColors.strong;
  if (score >= 60) return statusColors.warning;
  return statusColors.critical;
}

function getShortConfidenceWarning(conf, isSynthetic = false) {
  if (isSynthetic) {
    return {
      text: "⚠ Low confidence (synthetic text)",
      reason: conf?.reason || "Text was synthesized from dataset features.",
    };
  }
  if (!conf || conf.level === "high" || conf.level === "unavailable") {
    return null;
  }
  if (conf.level === "low" && conf.class_count >= 10) {
    return {
      text: `⚠ Low confidence (${conf.class_count} classes)`,
      reason: conf.reason,
    };
  }
  if (conf.level === "low") {
    return { text: "⚠ Low confidence", reason: conf.reason };
  }
  return { text: "⚠ Medium confidence", reason: conf.reason };
}

function buildLeakageIssue(leakage) {
  if (!leakage) return null;
  const exact = Number(leakage.exact_duplicates?.pair_count ?? 0);
  const normalized = Number(leakage.normalized_text_duplicates?.pair_count ?? 0);
  const embedding = Number(leakage.embedding_near_duplicates?.pair_count ?? 0);
  const parts = [];
  if (exact > 0) parts.push(`${exact.toLocaleString()} exact`);
  if (normalized > 0) parts.push(`${normalized.toLocaleString()} normalized`);
  if (embedding > 0) parts.push(`${embedding.toLocaleString()} near-identical`);
  if (parts.length === 0) return null;
  return {
    category: "Train/Test Leakage",
    severity: "CRITICAL",
    description: `Train/test overlap detected (${parts.join(", ")} pairs).`,
    fix_suggestion:
      "Remove overlapping rows between train and test splits before training or evaluation.",
  };
}

function HealthDashboard({ result, projectIntent }) {
  const overallScore = Number(result.overall_score ?? 0);
  const ringColor = selectRingColor(overallScore);

  // Domain-aware relevance engine outputs (null when no intent was supplied)
  const domainScore =
    result.domain_suitability_score === null || result.domain_suitability_score === undefined
      ? null
      : Number(result.domain_suitability_score);
  const hasProjectIntent = Boolean(projectIntent?.trim());
  const domainWarning = result.domain_warning || null;
  const checkStatus = result.check_status ?? result.text_summary?.check_status ?? {};
  const checkConfidence = result.check_confidence ?? {};
  const domainCheckStatus = checkStatus.domain_relevance ?? (domainScore == null ? "skipped" : "completed");
  const domainStatusLabel =
    domainScore === null
      ? ""
      : domainScore >= 60
      ? "Strong topic match"
      : domainScore >= 40
      ? "Moderate topic match"
      : "Weak topic match";
  const domainStatusColor =
    domainScore === null ? "" : domainScore >= 60 ? "#22c55e" : domainScore >= 40 ? "#f59e0b" : "#ef4444";
  const domainConfWarning = getShortConfidenceWarning(checkConfidence.domain_relevance);

  // True when no real text column existed and row text was synthesized from
  // numeric/categorical features: the text-based scores are low-confidence then.
  const textIsSynthetic = Boolean(result.text_summary?.text_is_synthetic);

  const missingValues = Object.values(result.tabular_summary?.missing_values ?? {}).map(Number);
  const avgMissing =
    missingValues.length > 0
      ? missingValues.reduce((sum, val) => sum + val, 0) / missingValues.length
      : 0;
  const imbalanceRatio = Number(result.tabular_summary?.imbalance_ratio ?? 1);
  const duplicateCount = Number(result.tabular_summary?.duplicate_rows?.count ?? 0);
  const noiseCount = Number(result.text_summary?.label_noise_issues?.length ?? 0);
  const inconCount = Number(result.text_summary?.semantic_inconsistencies?.length ?? 0);

  const missingFinding =
    avgMissing === 0 ? "No missing values" : `${avgMissing.toFixed(1)}% missing avg`;
  const balanceFinding =
    imbalanceRatio <= 1.5
      ? "Balanced classes"
      : imbalanceRatio <= 3.0
      ? `Slightly imbalanced (${imbalanceRatio}:1)`
      : imbalanceRatio <= 5.0
      ? `Mild imbalance (${imbalanceRatio}:1)`
      : imbalanceRatio <= 10.0
      ? `Imbalanced (${imbalanceRatio}:1)`
      : `Severely imbalanced (${imbalanceRatio}:1)`;
  const duplicateFinding =
    duplicateCount === 0
      ? "No duplicates"
      : duplicateCount === 1
      ? "1 duplicate row"
      : `${duplicateCount.toLocaleString()} duplicate rows`;
  const noiseFinding = (score) => {
    if (noiseCount > 0) {
      return `${noiseCount.toLocaleString()} suspicious label${noiseCount === 1 ? "" : "s"}`;
    }
    if (score != null && score < 100) return "Labels unrelated to text";
    return "No label noise flagged";
  };
  const semanticFinding = (score) => {
    if (inconCount > 0) {
      return `${inconCount.toLocaleString()} conflicting pair${inconCount === 1 ? "" : "s"}`;
    }
    if (score != null && score < 100) return "Similar texts differ in label";
    return "Consistent labels";
  };

  const metrics = [
    {
      label: "Missing Values",
      score: result.score_breakdown?.missing_values,
      statusKey: "missing_values",
      finding: () => missingFinding,
    },
    {
      label: "Class Balance",
      score: result.score_breakdown?.class_balance,
      statusKey: "class_balance",
      finding: () => balanceFinding,
    },
    {
      label: "Duplicates",
      score: result.score_breakdown?.duplicates,
      statusKey: "duplicates",
      finding: () => duplicateFinding,
    },
    {
      label: "Label Noise",
      score: result.score_breakdown?.label_noise,
      statusKey: "label_noise",
      rowCountKey: "label_noise_score",
      synthetic: textIsSynthetic,
      finding: noiseFinding,
    },
    {
      label: "Semantic Consistency",
      score: result.score_breakdown?.semantic_consistency,
      statusKey: "semantic_consistency",
      rowCountKey: "semantic_consistency_score",
      synthetic: textIsSynthetic,
      finding: semanticFinding,
    },
  ];

  const baseIssues = Array.isArray(result.issues) ? result.issues : [];
  const leakageIssue = buildLeakageIssue(result.text_summary?.train_test_leakage);
  const issues =
    leakageIssue && !baseIssues.some((item) => item.category === "Train/Test Leakage")
      ? [leakageIssue, ...baseIssues]
      : baseIssues;
  const strategies = Array.isArray(result.augmentation_strategies)
    ? result.augmentation_strategies
    : [];

  const handleDownload = () => {
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "dataset_audit_report.json";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div style={cardStyles.wrapper}>
      <div style={{ display: "grid", gap: "1.5rem" }}>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: "0.5rem" }}>
          <div
            style={{
              position: "relative",
              width: "240px",
              height: "240px",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              margin: "0 auto",
            }}
          >
            <PieChart width={240} height={240}>
              <Pie
                data={[
                  { name: "score", value: overallScore },
                  { name: "remaining", value: 100 - overallScore },
                ]}
                dataKey="value"
                startAngle={90}
                endAngle={-270}
                innerRadius={75}
                outerRadius={90}
                paddingAngle={0}
              >
                <Cell key="score" fill={ringColor} />
                <Cell key="remaining" fill="rgba(148, 163, 184, 0.18)" />
              </Pie>
            </PieChart>

            <div
              style={{
                position: "absolute",
                top: "50%",
                left: "50%",
                transform: "translate(-50%, -50%)",
                textAlign: "center",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                width: "132px",
                maxWidth: "132px",
                pointerEvents: "none",
              }}
            >
              <span
                style={{
                  fontSize: String(result.grade ?? "").length > 2 ? "20px" : "44px",
                  fontWeight: "bold",
                  color: "var(--text-primary)",
                  lineHeight: String(result.grade ?? "").length > 2 ? "1.1" : "1",
                  overflowWrap: "anywhere",
                }}
              >
                {result.grade}
              </span>
              <span style={{ fontSize: "15px", fontWeight: "600", color: "var(--text-secondary)", marginTop: "4px" }}>
                {result.overall_score.toFixed(2)} / 100
              </span>
              <span style={{ fontSize: "11px", fontWeight: "500", color: "var(--text-secondary)", opacity: 0.8, marginTop: "2px", lineHeight: "1.2" }}>
                Dataset Health Score
              </span>
            </div>
          </div>
          {result.grade === "Incomplete" && (
            <span
              style={{
                fontSize: "12px",
                color: "var(--color-yellow, #f59e0b)",
                textAlign: "center",
              }}
            >
              Grade incomplete — one or more checks did not complete.
            </span>
          )}
        </div>

        <div className="score-breakdown-grid" style={cardStyles.grid}>
          {metrics.map((metric) => {
            const status = checkStatus[metric.statusKey] ?? (metric.score == null ? "skipped" : "completed");
            const available = status === "completed" && metric.score != null;
            const numericScore = available ? Number(metric.score) : null;
            const statusLabel = !available
              ? status === "failed" ? "Check failed" : "Skipped"
              : numericScore > 80 ? "Healthy" : numericScore > 60 ? "Needs Attention" : "Critical";
            const statusColor = !available
              ? "var(--text-secondary)"
              : numericScore > 80 ? "#22c55e" : numericScore > 60 ? "#f59e0b" : "#ef4444";
            const warning = available
              ? getShortConfidenceWarning(checkConfidence[metric.statusKey], metric.synthetic)
              : null;

            const rowsChecked = metric.rowCountKey
              ? result.text_summary?.check_row_counts?.[metric.rowCountKey]
              : result.tabular_summary?.row_count;

            return (
              <div key={metric.label} style={cardStyles.metricCard}>
                <p style={cardStyles.label} title={metric.label}>
                  {metric.label}
                </p>
                <p style={cardStyles.value}>
                  {available ? metric.finding(numericScore) : statusLabel}
                </p>
                {available && (
                  <p style={cardStyles.smallScore}>
                    Score {numericScore.toFixed(2)} / 100 ·{" "}
                    <span style={{ color: statusColor }}>{statusLabel}</span>
                  </p>
                )}
                {available && rowsChecked != null && (
                  <span style={{ ...cardStyles.statusText, color: "var(--text-secondary)", marginTop: 0 }}>
                    {Number(rowsChecked).toLocaleString()} rows checked
                  </span>
                )}
                {warning && (
                  <p style={cardStyles.cardWarning} title={warning.reason}>
                    {warning.text}
                  </p>
                )}
                <div style={cardStyles.progressOuter}>
                  {available && <div style={cardStyles.progressInner(numericScore)} />}
                </div>
              </div>
            );
          })}
        </div>
        {/* Keep the domain card visible when intent was supplied but no text
            column was selected, so the missing prerequisite is explicit. */}
        {hasProjectIntent && (
          <div style={cardStyles.metricCard}>
            <p style={cardStyles.label}>Domain Suitability</p>
            {domainScore === null ? (
              <p style={{ ...cardStyles.statusText, color: "var(--text-secondary)", marginTop: 0 }}>
                {domainCheckStatus === "failed"
                  ? "Check failed."
                  : domainCheckStatus === "skipped"
                  ? "Check skipped."
                  : "Score unavailable."}
              </p>
            ) : (
              <>
                <p style={cardStyles.value}>{domainStatusLabel}</p>
                <p style={cardStyles.smallScore}>
                  Score {domainScore.toFixed(2)} / 100 ·{" "}
                  <span style={{ color: domainStatusColor }}>{domainStatusLabel}</span>
                </p>
                {domainConfWarning && (
                  <p style={cardStyles.cardWarning} title={domainConfWarning.reason}>
                    {domainConfWarning.text}
                  </p>
                )}
                <div style={cardStyles.progressOuter}>
                  <div style={cardStyles.progressInner(domainScore)} />
                </div>
              </>
            )}
            <p style={cardStyles.intentLine} title={projectIntent}>
              Intent: {projectIntent}
            </p>
          </div>
        )}
      </div>

      {textIsSynthetic && (
        <div style={cardStyles.domainAlert} role="note">
          <span style={cardStyles.domainAlertIcon} aria-hidden="true">
            ℹ
          </span>
          <span>
            No natural-language text column was found, so row text was built from the feature values.
            Label Noise, Semantic Consistency and Domain Suitability are low-confidence for this dataset
            and are excluded from the overall score. Rely on Missing Values, Class Balance and Duplicates.
          </span>
        </div>
      )}
      {!textIsSynthetic &&
        checkStatus.label_noise === "completed" &&
        result.check_confidence?.label_noise?.class_count >= 10 && (
        <div style={cardStyles.domainAlert} role="note">
          Label-noise confidence is low for {result.check_confidence.label_noise.class_count} classes (many-class cutoff: 10).
          The detector has a higher clean-data flag rate on high-class-count text datasets.
        </div>
      )}

      {domainWarning && (
        <div style={cardStyles.domainAlert} role="alert">
          <span style={cardStyles.domainAlertIcon} aria-hidden="true">
            ⚠
          </span>
          <span>{domainWarning}</span>
        </div>
      )}

      <div
        className="issues-download-grid"
        style={{
          display: "grid",
          gap: "1rem",
          gridTemplateColumns:
            issues.length > 0 || strategies.length > 0 ? "1.25fr 0.75fr" : "1fr",
        }}
      >
        {(issues.length > 0 || strategies.length > 0) && (
          <div style={{ display: "grid", gap: "1rem" }}>
            {issues.length > 0 && (
              <div style={cardStyles.issueCard}>
                <div style={cardStyles.issueHeader}>
                  <p style={cardStyles.sectionTitle}>Prioritized Issues</p>
                </div>
                {issues.map((issue, index) => {
                  const isLowConfidenceNoise =
                    issue.category === "Label Noise" &&
                    !textIsSynthetic &&
                    checkConfidence.label_noise?.class_count >= 10;
                  return (
                    <div
                      key={`${issue.category}-${index}`}
                      style={{ ...cardStyles.issueCard, ...badgeStyles[issue.severity] }}
                    >
                      <div style={cardStyles.issueHeader}>
                        <span style={{ fontWeight: 700 }}>{issue.category}</span>
                        <span
                          style={{
                            ...cardStyles.badge,
                            color:
                              isLowConfidenceNoise
                                ? "#f59e0b"
                                : issue.severity === "CRITICAL"
                                ? "#ef4444"
                                : issue.severity === "WARNING"
                                ? "#f59e0b"
                                : "#2563eb",
                          }}
                        >
                          {isLowConfidenceNoise ? `${issue.severity} · LOW CONFIDENCE` : issue.severity}
                        </span>
                      </div>
                      <p style={{ margin: 0, color: "var(--text-primary)", fontSize: "0.95rem" }}>
                        {issue.description}
                      </p>
                      <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: "0.9rem" }}>
                        {isLowConfidenceNoise
                          ? `Low confidence (${checkConfidence.label_noise.class_count} classes): clean many-class text datasets produce more false-positive flags. Review flagged rows as candidates only before changing labels.`
                          : issue.fix_suggestion}
                      </p>
                    </div>
                  );
                })}
              </div>
            )}

            {strategies.length > 0 && (
              <div style={cardStyles.issueCard}>
                <div style={cardStyles.issueHeader}>
                  <p style={cardStyles.sectionTitle}>Augmentation & Remediation Plans</p>
                </div>
                {strategies.map((strategy, index) => (
                  <div
                    key={`${strategy.strategy_name}-${index}`}
                    style={{ marginBottom: index < strategies.length - 1 ? "0.9rem" : 0 }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        gap: "1rem",
                        marginBottom: "0.55rem",
                      }}
                    >
                      <p style={{ margin: 0, fontWeight: 700 }}>{strategy.strategy_name}</p>
                      <span
                        style={{
                          ...cardStyles.badge,
                          color: "var(--text-primary)",
                          backgroundColor: "var(--bg-input)",
                        }}
                      >
                        Priority {strategy.priority}
                      </span>
                    </div>
                    <p style={{ margin: 0, color: "var(--text-secondary)", fontSize: "0.9rem" }}>
                      {strategy.target_issue}
                    </p>
                    <p style={{ margin: "0.35rem 0 0", color: "var(--text-primary)", fontSize: "0.95rem" }}>
                      {strategy.method}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        <div
          style={{
            backgroundColor: "var(--bg-surface)",
            border: "1px solid var(--border-color, rgba(255, 255, 255, 0.05))",
            borderRadius: "12px",
            padding: "24px",
            display: "flex",
            flexDirection: "column",
            gap: "12px",
            alignSelf: "flex-start",
            width: "100%",
          }}
        >
          <div>
            <p style={{ margin: 0, fontWeight: 700, fontSize: "1rem" }}>System Report</p>
            <p style={{ margin: "8px 0 0", color: "var(--text-secondary)", fontSize: "0.95rem" }}>
              Download the full JSON payload for offline review and archival.
            </p>
          </div>
          <button style={cardStyles.downloadButton} onClick={handleDownload}>
            Download Full Report (JSON)
          </button>
        </div>
      </div>

      <SchemaAndOutlierSummary
        schemaValidation={result.tabular_summary?.schema_validation}
        outliers={result.tabular_summary?.outliers}
      />
      <DataProfilePanel profile={result.tabular_summary?.profile} />
      <FixPreviewPanel
        fileId={result.file_id}
        labelColumn={result.text_summary?.label_column ?? null}
      />
      {result.text_summary && (
        <DuplicateAnalysisSummary
          analysis={result.text_summary.duplicate_analysis}
          status={checkStatus.text_duplicate_analysis}
        />
      )}
      {result.text_summary?.text_column && <DatasetChat fileId={result.file_id} />}
    </div>
  );
}

export default HealthDashboard;