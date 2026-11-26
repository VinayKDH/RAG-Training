"""Table rendering used by every lab notebook."""

from enterprise_rag.evaluation.ablation import AblationRow
from enterprise_rag.lab import ablation_table, format_table


def test_columns_align_and_floats_are_rounded() -> None:
    lines = format_table(["name", "score"], [("alpha", 0.123456), ("b", 1)]).splitlines()
    assert lines == [
        "name   score",
        "-----  -----",
        "alpha  0.123",
        "b      1    ",
    ]


def test_ablation_table_has_one_row_per_strategy() -> None:
    rows = [AblationRow("dense", 1.0, 0.9, 0.9, 0.8, 1.0), AblationRow("hybrid", 1.0, 1.0, 1.0, 0.9, 1.0)]
    lines = ablation_table(rows).splitlines()
    assert len(lines) == 4 and lines[2].startswith("dense") and "evidence_mrr" in lines[0]
