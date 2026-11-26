"""Plain-text tables so notebooks print results the same way everywhere."""

from collections.abc import Sequence

from enterprise_rag.constants import REPORT_ABLATION_HEADERS, REPORT_COLUMN_GAP, REPORT_FLOAT_DIGITS
from enterprise_rag.evaluation.ablation import AblationRow


def _cell(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.{REPORT_FLOAT_DIGITS}f}"
    return str(value)


def format_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Left-aligned text table; floats are shown with a fixed number of digits."""
    grid = [list(headers), *[[_cell(value) for value in row] for row in rows]]
    widths = [max(len(line[i]) for line in grid) for i in range(len(headers))]
    gap = " " * REPORT_COLUMN_GAP
    lines = [gap.join(text.ljust(width) for text, width in zip(line, widths, strict=True)) for line in grid]
    lines.insert(1, gap.join("-" * width for width in widths))
    return "\n".join(lines)


def ablation_table(rows: Sequence[AblationRow]) -> str:
    return format_table(
        REPORT_ABLATION_HEADERS,
        [
            (r.strategy, r.recall_at_k, r.mrr, r.ndcg_at_k, r.evidence_mrr, r.context_recall)
            for r in rows
        ],
    )
