import pandas as pd

from backend.services.schema_service import infer_schema


def test_hinted_integer_label_outranks_unhinted_string_label():
    df = pd.DataFrame(
        {
            "target": [0, 1, 0, 1],
            "response": ["yes", "no", "yes", "no"],
        }
    )

    assert infer_schema(df)["inferred_label_column"] == "target"


def test_earlier_of_two_hinted_string_columns_wins():
    df = pd.DataFrame(
        {
            "class_name": ["A", "B", "A", "B"],
            "target": ["positive", "negative", "positive", "negative"],
        }
    )

    assert infer_schema(df)["inferred_label_column"] == "class_name"


def test_long_text_column_is_inferred_separately_from_label():
    df = pd.DataFrame(
        {
            "review": [
                "A detailed review with enough characters to qualify as a text column."
                for _ in range(4)
            ],
            "sentiment": ["positive", "negative", "positive", "negative"],
        }
    )

    result = infer_schema(df)

    assert result["inferred_text_column"] == "review"
    assert result["inferred_label_column"] == "sentiment"
