"""Directly annotated, synthetic clause fixtures separate from the demo cards."""

from synthface.records import Document, extract

from .files import save_csv

# One or more source mentions per example, scored by type and literal normalized value.
CASES = [
    ("Alias: Oru Lake. Age: 42.", {"alias": "Oru Lake", "age": "42"}),
    ("Role: map maker. Region: Nine Pines.", {"role": "map maker", "region": "Nine Pines"}),
    ("ALIAS: Zev-Mir. Age: unknown.", {"alias": "Zev-Mir"}),
    ("Age: 091. Role: weaver.", {"age": "091", "role": "weaver"}),
    ("Known as Kova. From Old Harbour.", {"alias": "Kova", "region": "Old Harbour"}),
    ("Goes by Mavi Dell. Aged 28.", {"alias": "Mavi Dell", "age": "28"}),
    ("Works as an archivist. Based in Nera.", {"role": "archivist", "region": "Nera"}),
    ("Occupation: potter. Age is 46.", {"role": "potter", "age": "46"}),
    ("Serves as a guide. Call sign: Venn.", {"role": "guide", "alias": "Venn"}),
    ("Home region: Aster. Alias: Tira.", {"region": "Aster", "alias": "Tira"}),
    ("An illustrator living in Midlake.", {"role": "illustrator", "region": "Midlake"}),
    ("Age: 255. Alias: undisclosed.", {}),
    ("Region: unknown. Code: Ferris.", {}),
    ("Known as Delta Three. Role: pilot.", {"alias": "Delta Three", "role": "pilot"}),
    ("The card lists Nola as the curator.", {"alias": "Nola", "role": "curator"}),
    ("From memory, the archive is empty.", {}),
    (
        "Region: Low Vale; Age: 33; Role: conservator.",
        {"region": "Low Vale", "age": "33", "role": "conservator"},
    ),
    ("Age: not recorded. From North Fen.", {"region": "North Fen"}),
    ("Alias:  Rumi   Dane. Region: Mist.", {"alias": "Rumi Dane", "region": "Mist"}),
    ("No further notes.", {}),
]


def evaluate_text(root):
    summary, details = [], []
    for baseline in (True, False):
        method = "labels" if baseline else "context"
        tp = fp = fn = 0
        for i, (text, expected) in enumerate(CASES):
            record = extract([Document(str(i), text)], baseline=baseline)
            found = {(k, e["text"]) for k, v in record["fields"].items() for e in v["evidence"]}
            gold = set(expected.items())
            tp += len(found & gold)
            fp += len(found - gold)
            fn += len(gold - found)
            details.append(
                dict(
                    method=method,
                    case=i,
                    text=text,
                    expected=str(sorted(gold)),
                    extracted=str(sorted(found)),
                )
            )
        summary.append(
            dict(
                method=method,
                tp=tp,
                fp=fp,
                fn=fn,
                precision=tp / (tp + fp),
                recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn),
            )
        )
    save_csv(root / "text.csv", summary)
    save_csv(root / "text_cases.csv", details)
