"""Token normalisation shared by the advanced modules.

`tokenize_lexical` deliberately keeps dots inside tokens so versions (`2.8.1`) and hostnames
survive, which also means a sentence-final "team." differs from "team". Anything that
*compares* words across texts must strip that punctuation first.
"""

from enterprise_rag.constants import PUNCTUATION_TO_STRIP, STOPWORDS
from enterprise_rag.indexing.bm25_index import tokenize_lexical


def normalized_tokens(text: str) -> list[str]:
    cleaned = (token.strip(PUNCTUATION_TO_STRIP) for token in tokenize_lexical(text))
    return [token for token in cleaned if token]


def content_tokens(text: str, min_length: int = 3) -> set[str]:
    """Distinct meaningful words: punctuation stripped, stopwords and short words removed."""
    return {t for t in normalized_tokens(text) if len(t) >= min_length and t not in STOPWORDS}
