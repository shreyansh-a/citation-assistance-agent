import time
import requests
import re
import xmltodict
import json
from tqdm import tqdm
from parse_bib import load_bib, extract_fields

FIELDS     = "title,abstract,year,externalIds"
SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
PAPER_URL  = "https://api.semanticscholar.org/graph/v1/paper/{paper_id}"
BATCH_URL  = "https://api.semanticscholar.org/graph/v1/paper/batch"
ARXIV_URL  = "https://export.arxiv.org/api/query?id_list={arxiv_id}"

ARXIV_PATTERN = re.compile(r"(?:arxiv\.org/abs/|arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)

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

def _extract_arxiv_id(rec: dict) -> str | None:
    """
    Try to find an arXiv ID in the record's fields.
    Checks: 'eprint', 'arxivid', and 'url'.
    """
    candidates = [
        rec.get("eprint", ""),
        rec.get("arxivid", ""),
        rec.get("url", ""),
    ]
    for text in candidates:
        m = ARXIV_PATTERN.search(text)
        if m:
            # strip version suffix for a stable lookup
            return m.group(1).split("v")[0]
    return None

def fetch_by_arxiv(arxiv_id: str, session: requests.Session) -> str | None:
    """
    Fetch abstract from the arXiv Atom API.
    Returns the abstract string, or None if not found.
    """
    url = ARXIV_URL.format(arxiv_id=arxiv_id)
    try:
        r = session.get(url, timeout=10)
    except Exception as e:
        print(f" Error for {rec['key']}: {e}, skipping.")
        return None
    if r.status_code != 200:
        return None

    parsed = xmltodict.parse(r.text)
    entry  = parsed.get("feed", {}).get("entry")

    if not entry:
        return None

    # if multiple entries returned, take the first
    if isinstance(entry, list):
        entry = entry[0]

    abstract = entry.get("summary", "").strip()

    # normalise stray newlines in arXiv abstracts
    abstract = " ".join(abstract.split())
    return abstract or None

def enrich_records(
    records: list[dict],
    rate_limit_pause: float = 3.5,
) -> list[dict]:
    """
    Add abstracts to records that are missing them.
    Tries semantic scholar first, falls back to arXiv search.
    Mutates records in-place and returns them.
    """
    missing = [r for r in records if not r["has_abstract"]]
    print(f"Enriching {len(missing)} entries...")

    session = requests.Session()
    session.headers.update({"User-Agent": "bib-rag-project/1.0"})

    enriched = 0
    sources  = {"doi": 0, "title": 0, "arxiv": 0}
    failed   = []

    for rec in tqdm(missing):
        abstract = None
        source = None

        # strategy 1: DOI (fast, exact)
        doi = rec.get("doi", "").strip()
        if doi and not abstract:
            abstract = fetch_by_doi(doi, session)
            if abstract: source = "doi"

        # strategy 2: title search (slower, fuzzy)
        if not abstract and rec["title"]:
            abstract = fetch_by_title(rec["title"], session)
            if abstract: source = "title"

        # strategy 3: arXiv ID → arXiv Atom API (last fallback)
        if not abstract:
            arxiv_id = _extract_arxiv_id(rec)
            if arxiv_id:
                abstract = fetch_by_arxiv(arxiv_id, session)
                if abstract: source = "arxiv"

        if abstract:
            rec["abstract"]      = abstract
            rec["has_abstract"]  = True
            rec["abstract_source"] = source
            # rebuild embed_text with the new abstract
            rec["embed_text"] = (
                f"Title: {rec['title']}\n"
                f"Abstract: {abstract}\n"
                f"Keywords: {', '.join(rec['keywords'])}"
            )
            enriched += 1
            sources[source] += 1
        else:
            failed.append(rec["key"])

        time.sleep(rate_limit_pause)  # stay within free-tier limits

    print(f"\nEnriched : {enriched}/{len(missing)}")
    print(f"  via DOI   : {sources['doi']}")
    print(f"  via title : {sources['title']}")
    print(f"  via arXiv : {sources['arxiv']}")
    if failed:
        print(f"Not found: {', '.join(failed)}")
    return records


# --- usage ---
if __name__ == "__main__":
    records = extract_fields(load_bib("references.bib"))
    records = enrich_records(records)
    with open("records_enriched.json", "w") as f:
        json.dump(records, f, indent=2)
