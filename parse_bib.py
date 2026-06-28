import bibtexparser
from bibtexparser.bparser import BibTexParser
from bibtexparser.customization import convert_to_unicode
import json


def load_bib(path: str) -> list[dict]:
    """Parse a .bib file and return a list of cleaned entry dicts."""
    parser = BibTexParser(common_strings=True)
    parser.customization = convert_to_unicode  # handle {\'e} etc.

    with open(path, encoding="utf-8") as f:
        db = bibtexparser.load(f, parser=parser)

    return db.entries  # list of dicts, one per entry


def extract_fields(entries: list[dict]) -> list[dict]:
    """Extract title, abstract, keywords + metadata per entry."""
    records = []

    for entry in entries:
        key      = entry.get("ID", "")           # bibtex cite key
        title    = entry.get("title", "").strip()
        abstract = entry.get("abstract", "").strip()
        keywords = entry.get("keywords", "").strip()
        authors  = entry.get("author", "").strip()
        year     = entry.get("year", "").strip()
        doi      = entry.get("doi", "").strip()    # doi, eprint arxivid, and url are for lookup during enrichment
        eprint   = entry.get("eprint", "").strip()
        arxivid  = entry.get("arxivid", "").strip()
        url      = entry.get("url", "").strip()

        # skip entries without a title
        if not title:
            continue

        # normalise keyword separators (some bibs use ";" some use ",")
        kw_list = [
            k.strip()
            for k in keywords.replace(";", ",").split(",")
            if k.strip()
        ]

        # build a single string for embedding
        embed_text = f"Title: {title}\n"
        if abstract:
            embed_text += f"Abstract: {abstract}\n"
        if kw_list:
            embed_text += f"Keywords: {', '.join(kw_list)}"

        records.append({
            "key":        key,
            "title":     title,
            "abstract":  abstract,
            "keywords":  kw_list,
            "authors":   authors,
            "year":      year,
            "doi":       doi,
            "eprint":     eprint,
            "arxivid":   arxivid,
            "url":       url,
            "embed_text": embed_text,  # ready for embedding
            "has_abstract": bool(abstract),    # enrich the entries that do not have abstract
        })

    return records


def audit(records: list[dict]) -> None:
    """Print a quick quality summary."""
    total        = len(records)
    no_abstract  = sum(1 for r in records if not r["has_abstract"])
    no_keywords  = sum(1 for r in records if not r["keywords"])

    print(f"Total entries   : {total}")
    print(f"Missing abstract: {no_abstract} ({no_abstract/total:.0%})")
    print(f"Missing keywords: {no_keywords} ({no_keywords/total:.0%})")

    # show entries that need abstract enrichment
    needs_enrichment = [r["key"] for r in records if not r["has_abstract"]]
    if needs_enrichment:
        print(f"\nEntries to enrich:\n  " + "\n  ".join(needs_enrichment[:10]))


if __name__ == "__main__":
    entries = load_bib("references.bib")
    records = extract_fields(entries)
    audit(records)

    # preview first record
    print("\n--- first record ---")
    print(json.dumps(records[0], indent=2))
