"""Source-preserving entity extraction from a fictional portrait archive."""

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    source: str
    text: str

    def __post_init__(self):
        if (
            not isinstance(self.source, str)
            or not self.source.strip()
            or not isinstance(self.text, str)
        ):
            raise ValueError("A document needs a source identifier and text")


_FIELDS = {
    "alias": ("alias", r"known as|goes by|call sign"),
    "region": ("region", r"based in|from|home region"),
    "role": ("role", r"works as(?: an?)?|occupation|serves as(?: an?)?"),
    "age": ("age", r"aged|age is"),
}
_VALUE = r"[A-Za-z][A-Za-z'-]*(?: [A-Za-z][A-Za-z'-]*){0,2}"
_MISSING = {
    "unknown",
    "unavailable",
    "unspecified",
    "undisclosed",
    "not recorded",
    "missing",
    "none",
}


def documents(i):
    """Provide one card and one note. Deliberate gaps and disagreements are retained."""
    names = ("Vela", "Orin", "Sola", "Tavi", "Kiro", "Nemi", "Luma", "Pavo", "Eris", "Ziri")
    places = ("Orilan", "Myr Vale", "Altair Quay", "Sable Reach", "Norell")
    roles = ("cartographer", "archivist", "ceramist", "weaver", "botanist", "pilot", "composer")
    alias = names[i % 10] + " " + names[(i // 10 + 3) % 10]
    region = places[i % 5]
    role = roles[(i * 3) % 7]
    card = f"Alias: {alias}. Region: {region}."
    if i % 4 != 0:
        card += f" Age: {20 + i % 49}."
    other = places[(i + 1) % 5] if i % 7 == 0 else region
    note = f"Known as {alias}. Based in {other}."
    if i % 9 != 0:
        note += f" Works as a {role}."
    return [Document(f"card-{i:03}", card), Document(f"note-{i:03}", note)]


def normalize(text):
    return re.sub(r"[ \t]+", " ", unicodedata.normalize("NFKC", text)).strip()


def extract(docs, *, baseline=False):
    """Offsets refer to normalized sources. A disputed field never gets a single value."""
    sources = {}
    evidence = {k: [] for k in _FIELDS}
    for doc in docs:
        if doc.source in sources:
            raise ValueError("Duplicate source")
        text = sources[doc.source] = normalize(doc.text)
        for key, (label, phrases) in _FIELDS.items():
            cue = rf"{label}\s*:\s*"
            if not baseline:
                cue = rf"(?:{cue}|(?:{phrases})\s*[:=]?\s+)"
            value = r"[0-9]{1,3}" if key == "age" else _VALUE
            pattern = rf"(?:^|[.\n,;!?])\s*{cue}({value})(?=\s*(?:$|[.\n,;!?]))"
            for match in re.finditer(pattern, text, re.I):
                raw = match.group(1)
                if raw.casefold() in _MISSING or (key == "age" and not 0 < int(raw) <= 120):
                    continue
                evidence[key].append(
                    dict(source=doc.source, start=match.start(1), end=match.end(1), text=raw)
                )
    fields = {}
    for key, spans in evidence.items():
        values = {s["text"].casefold() for s in spans}
        state = "missing" if not values else "supported" if len(values) == 1 else "conflict"
        value = spans[0]["text"] if state == "supported" else None
        if key == "age" and value is not None:
            value = int(value)
        fields[key] = dict(value=value, state=state, evidence=spans)
    return dict(sources=sources, fields=fields)
