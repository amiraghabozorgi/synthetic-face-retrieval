import pytest

from synthface.records import Document, documents, extract


def test_normalized_evidence():
    record = extract([Document("a", "  Alias:  Teva   Lin. From North Bay. Aged 29.")])
    for name, value in (("alias", "Teva Lin"), ("region", "North Bay"), ("age", 29)):
        field = record["fields"][name]
        assert field["value"] == value
        span = field["evidence"][0]
        assert record["sources"]["a"][span["start"] : span["end"]] == str(value)


def test_missing():
    record = extract([Document("a", "Alias: unknown. Age: 999. Role: none.")])
    assert all(f["state"] == "missing" and f["value"] is None for f in record["fields"].values())


def test_conflict():
    field = extract(documents(7))["fields"]["region"]
    assert field["state"] == "conflict" and field["value"] is None and len(field["evidence"]) == 2


def test_repetition():
    data = extract([Document("first", "Role: Pilot."), Document("second", "Works as a pilot.")])
    assert data["fields"]["role"]["state"] == "supported"
    assert len(data["fields"]["role"]["evidence"]) == 2


def test_source_ids():
    with pytest.raises(ValueError):
        Document("", "abc")
    with pytest.raises(ValueError):
        extract(documents(1) * 2)


def test_baseline():
    docs = [Document("card", "Known as Xen. Age: 30.")]
    assert extract(docs, baseline=True)["fields"]["alias"]["value"] is None
    assert extract(docs)["fields"]["alias"]["value"] == "Xen"
