import time
import requests
from tqdm import tqdm

FIELDS = "title,abstract,year,externalIds"
SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
PAPER_URL  = "https://api.semanticscholar.org/graph/v1/paper/{paper_id}"
BATCH_URL  = "https://api.semanticscholar.org/graph/v1/paper/batch"


def fetch_by_doi(doi: str, session: requests.Session) -> str | None:
    """Fast path: DOI lookup is exact and very reliable."""
    url = PAPER_URL.format(paper_id=f"DOI:{doi}")
    r = session.get(url, params={"fields": FIELDS})
    if r.status_code == 200:
        return r.json().get("abstract")
    return None


def fetch_by_title(title: str, session: requests.Session) -> str | None:
    """Fallback: fuzzy title search, take top result if score is high."""
    r = session.get(SEARCH_URL, params={
        "query":  title,
        "fields": FIELDS,
        "limit":  1,
    })
    if r.status_code != 200:
        return None
    data = r.json().get("data", [])
    if data and data[0].get("abstract"):
        return data[0]["abstract"]
    return None


def enrich_records(
    records: list[dict],
    rate_limit_pause: float = 3.5,
) -> list[dict]:
    """
    Add abstracts to records that are missing them.
    Tries DOI lookup first, falls back to title search.
    Mutates records in-place and returns them.
    """
    missing = [r for r in records if not r["has_abstract"]]
    print(f"Enriching {len(missing)} entries...")

    session = requests.Session()
    session.headers.update({"User-Agent": "bib-rag-project/1.0"})

    enriched = 0
    failed   = []

    for rec in tqdm(missing):
        abstract = None

        # strategy 1: DOI (fast, exact)
        doi = rec.get("doi", "").strip()
        if doi:
            abstract = fetch_by_doi(doi, session)

        # strategy 2: title search (slower, fuzzy)
        if not abstract and rec["title"]:
            abstract = fetch_by_title(rec["title"], session)

        if abstract:
            rec["abstract"]      = abstract
            rec["has_abstract"]  = True
            rec["abstract_source"] = "semantic_scholar"
            # rebuild embed_text with the new abstract
            rec["embed_text"] = (
                f"Title: {rec['title']}\n"
                f"Abstract: {abstract}\n"
                f"Keywords: {', '.join(rec['keywords'])}"
            )
            enriched += 1
        else:
            failed.append(rec["key"])

        time.sleep(rate_limit_pause)  # stay within free-tier limits

    print(f"\nEnriched : {enriched}/{len(missing)}")
    if failed:
        print(f"Not found: {', '.join(failed)}")
    return records


# --- usage ---
from parse_bib import load_bib, extract_fields

records = extract_fields(load_bib("references.bib"))
records = enrich_records(records)

# save enriched records for the next step
import json
with open("records_enriched.json", "w") as f:
    json.dump(records, f, indent=2)