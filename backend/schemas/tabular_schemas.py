from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class FileUploadResponse(BaseModel):
    file_id: str
    # Schema auto-detection guesses made by profiling the first ~1000 rows.
    # Either can be None when no column matched the heuristics.
    inferred_text_column: Optional[str] = None
    inferred_label_column: Optional[str] = None
    columns: List[str] = []


class ColumnSchemaRule(BaseModel):
    data_type: Literal[
        "string",
        "integer",
        "number",
        "boolean",
        "datetime",
        "category",
    ] | None = None
    required: bool = False
    nullable: bool = True
    minimum: int | float | str | None = None
    maximum: int | float | str | None = None
    allowed_values: list[Any] | None = None


class AuditRequest(BaseModel):
    file_id: str
    label_column: str
    schema_rules: dict[str, ColumnSchemaRule] = Field(default_factory=dict)


class SchemaValidationError(BaseModel):
    column: str
    row_index: int | None = None
    rule: str
    expected: str
    actual: Any = None
    message: str


class SchemaRuleSuggestion(BaseModel):
    column: str
    data_type: str
    suggested_required: bool
    source: str
    minimum: Any = None
    maximum: Any = None
    allowed_values: list[Any] | None = None


class SchemaValidationResult(BaseModel):
    confirmed_rule_count: int = 0
    error_count: int = 0
    errors: list[SchemaValidationError] = Field(default_factory=list)
    errors_truncated: bool = False
    suggestions: list[SchemaRuleSuggestion] = Field(default_factory=list)


class OutlierExample(BaseModel):
    column: str
    row_index: int
    value: Any
    value_truncated: bool
    reason: str
    text_length: int | None = None
    lower_fence: float | None = None
    upper_fence: float | None = None


class OutlierGroup(BaseModel):
    count: int = 0
    method: str
    minimum_sample_size: int
    examples: list[OutlierExample] = Field(default_factory=list)
    examples_truncated: bool = False


class OutlierDetectionResult(BaseModel):
    numeric: OutlierGroup
    text: OutlierGroup


class DuplicateRows(BaseModel):
    count: int
    indices: List[int]


class AuditResponse(BaseModel):
    file_id: str
    row_count: int
    column_count: int
    class_distribution: Dict[str, int]
    imbalance_ratio: float
    duplicate_rows: DuplicateRows
    missing_values: Dict[str, float]
    schema_validation: SchemaValidationResult
    outliers: OutlierDetectionResult
    health_hints: List[str]


class TextInconsistency(BaseModel):
    idx_1: int
    idx_2: int
    text_1: str
    text_2: str
    label_1: str
    label_2: str
    similarity: float


class LabelNoiseIssue(BaseModel):
    idx: int
    text: str
    given_label: str
    suggested_label: str
    label_quality: float


class SpuriousToken(BaseModel):
    token: str
    correlation_score: float


class CheckConfidence(BaseModel):
    level: str
    reason: str
    sample_rows: Optional[int] = None
    total_rows: Optional[int] = None
    sample_coverage: Optional[float] = None
    class_count: Optional[int] = None


class TextAuditRequest(BaseModel):
    file_id: str
    text_column: str
    label_column: str
    # Optional free-text description of the user's project goal; when present,
    # the backend runs the domain relevance check against the text column.
    project_intent: Optional[str] = None
    test_file_id: Optional[str] = None
    test_text_column: Optional[str] = None
    split_column: Optional[str] = None
    train_split_value: str = "train"
    test_split_value: str = "test"


class TextAuditResponse(BaseModel):
    file_id: str
    text_column: str
    label_column: str
    row_count: int
    training_row_count: Optional[int] = None
    semantic_inconsistencies: list[TextInconsistency]
    label_noise_issues: list[LabelNoiseIssue]
    spurious_correlations: dict[str, list[SpuriousToken]]
    inconsistency_count: int
    noise_issue_count: int
    label_noise_checked_rows: int
    check_row_counts: dict[str, int]
    check_status: dict[str, str]
    check_reasons: dict[str, str] = Field(default_factory=dict)
    check_confidence: dict[str, CheckConfidence]
    duplicate_analysis: Optional[dict] = None
    train_test_leakage: Optional[dict] = None
    health_hints: list[str]
    # Domain-aware relevance engine outputs (None when no project_intent given)
    domain_suitability_score: Optional[float] = None
    domain_warning: Optional[str] = None


class IssueItem(BaseModel):
    category: str        # e.g. "Label Noise", "Class Imbalance", "Missing Values"
    severity: str        # exactly one of: "CRITICAL", "WARNING", "INFO"
    description: str     # human-readable explanation
    fix_suggestion: str  # concrete actionable fix


class AugmentationStrategy(BaseModel):
    strategy_name: str   # e.g. "Oversample minority class", "Text Synonym Replacement"
    target_issue: str    # which issue this addresses
    method: str          # e.g. "SMOTE", "Random Oversampling", "NLPAug / Synonym Replacement"
    priority: int        # 1 = highest priority


class FullAuditRequest(BaseModel):
    file_id: str
    label_column: str
    text_column: Optional[str] = None
    # text_column is optional — if None, we skip text NLP audit sequences
    # Optional free-text description of the user's project goal; when present
    # (and a text_column is analyzed), the backend runs the domain relevance
    # check against the text column semantics.
    project_intent: Optional[str] = None
    test_file_id: Optional[str] = None
    test_text_column: Optional[str] = None
    split_column: Optional[str] = None
    train_split_value: str = "train"
    test_split_value: str = "test"
    schema_rules: dict[str, ColumnSchemaRule] = Field(default_factory=dict)


class HealthScoreReport(BaseModel):
    file_id: str
    overall_score: float                  # 0.0 to 100.0, rounded to 2 decimals
    score_breakdown: dict[str, Optional[float]]
    # e.g. {"missing_values": 95.0, "class_balance": 60.0, "label_noise": 85.0}
    grade: str                            # A/B/C/D, or "Incomplete" when a scored check is unavailable
    issues: list[IssueItem]               # sorted by severity: CRITICAL first
    augmentation_strategies: list[AugmentationStrategy]
    tabular_summary: dict                 # raw tabular audit JSON payload details
    text_summary: Optional[dict] = None   # None if no text_column was assigned or analyzed
    check_status: dict[str, str]
    check_reasons: dict[str, str] = Field(default_factory=dict)
    check_confidence: dict[str, CheckConfidence]
    # Domain-aware relevance engine outputs (None when no project_intent given
    # or no text column was analyzed)
    domain_suitability_score: Optional[float] = None
    domain_warning: Optional[str] = None
