from project.learning import ExemplarStore, _jaccard


def test_jaccard_similarity():
    assert _jaccard("open ticket sla breach", "open ticket sla breach") == 1.0
    assert _jaccard("abc", "xyz") == 0.0
    assert 0 < _jaccard("compute the invoice total", "compute the total invoice now") < 1


def test_exemplar_store_memory_fallback():
    s = ExemplarStore.__new__(ExemplarStore)
    import threading
    s._lock = threading.Lock()
    s._backend = "memory"
    s._items = []
    s.add("t1", "finance", "compute the discounted total with tax", "68.82", "groq", 1.0)
    assert s.count() == 1
    hit = s.nearest("compute the discounted total with tax please")
    assert hit is not None
    assert hit.answer == "68.82"
    assert hit.similarity > 0.6


def test_exemplar_no_match_low_similarity():
    s = ExemplarStore.__new__(ExemplarStore)
    import threading
    s._lock = threading.Lock()
    s._backend = "memory"
    s._items = []
    s.add("t1", "finance", "reconcile invoice payments", "2", "groq", 1.0)
    hit = s.nearest("what is the capital of france")
    assert hit is None or hit.similarity < 0.3
