import pytest

from scholarvoice.retrieval import BM25, matched_terms, tokenize


def test_tokenizer_lowercases_and_drops_short_tokens():
    assert tokenize("A B+Tree is FAST, really!") == ["tree", "is", "fast", "really"]


def test_tokenizer_keeps_arabic_words():
    assert tokenize("الفهرس يسرع البحث") == ["الفهرس", "يسرع", "البحث"]


def test_bm25_ranks_the_matching_document_first():
    index = BM25([
        "database index speeds up lookups",
        "planner chooses a join order",
        "totally unrelated lecture material",
    ])
    scores = index.scores("index lookup")
    assert scores[0] > scores[1] == scores[2] == 0


def test_bm25_unknown_query_scores_zero():
    index = BM25(["database index", "query planner"])
    assert index.scores("zebra") == [0.0, 0.0]


def test_bm25_empty_query_scores_zero():
    index = BM25(["database index", "query planner"])
    assert index.scores("") == [0.0, 0.0]


def test_bm25_empty_corpus_returns_empty():
    assert BM25([]).scores("anything") == []


def test_rare_terms_outweigh_common_terms():
    index = BM25([
        "index index index lookup",
        "index index index planner",
        "index index index zebra",
    ])
    zebra = index.scores("zebra")[2]
    common = index.scores("index")[0]
    assert zebra > common


def test_scores_are_deterministic_and_rounded():
    index = BM25(["alpha beta", "beta gamma"])
    first = index.scores("beta")
    second = index.scores("beta")
    assert first == second
    assert all(round(score, 6) == score for score in first)


def test_term_length_changes_frequency_norm():
    short = BM25(["index lookup", "index lookup extra words here"])
    scores = short.scores("index")
    assert scores[0] > scores[1] > 0


@pytest.mark.parametrize("query", ["INDEX", "index", "Index"])
def test_scoring_is_case_insensitive(query):
    index = BM25(["index lookup"])
    assert index.scores(query)[0] > 0


def test_matched_terms_keep_query_order_and_dedupe():
    terms = matched_terms("Index lookup and indexing lookup", "An index lookup uses indexing.")
    assert terms == ["index", "lookup", "indexing"]


def test_matched_terms_ignore_absent_terms_and_cap():
    assert matched_terms("zebra index", "an index entry") == ["index"]
    terms = matched_terms(" ".join(f"term{index}" for index in range(20)), " ".join(f"term{index}" for index in range(20)))
    assert len(terms) == 12
