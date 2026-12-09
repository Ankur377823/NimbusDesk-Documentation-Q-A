from rag.retrieval.hybrid import rrf

def test_rrf_prefers_chunks_in_both_lists():
    # A is 1st in both lists, B and C appear in only one
    assert rrf([["A", "B"], ["A", "C"]]) == ["A", "B", "C"]