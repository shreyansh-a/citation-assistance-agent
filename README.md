# BibRAG: Citation assistant for acadmeic writing
A RAG pipeline that takes a collection of references (.bib) and a text input and returns the most relevant citations for the given text.

# How it works

```
references.bib
      ↓
Parse entries (title, abstract, keywords)
      ↓
Enrich missing abstracts (Semantic Scholar → arXiv fallback)
      ↓
Embed with SPECTER2 (academic embedding model)
      ↓
Index into ChromaDB (local vector store)
      ↓
Query: paste a paragraph
      ↓
Hybrid retrieval: SPECTER2 cosine + BM25 keyword → fused with RRF
      ↓
GPT-4o-mini ranks and explains the top citations
      ↓
Output: ranked @bibtex keys with one-line justifications
```
---

# Features

- Structured .bib parsing: extracts title, abstract, keywords, authors, year per entry
- Automatic abstract enrichment: three-stage fallback: DOI lookup → title search → arXiv ID, all via free public APIs
- Academic embeddings: uses SPECTER2, trained on citation relationships between papers
- Hybrid search: combines semantic similarity (SPECTER2) with keyword matching (BM25) via Reciprocal Rank Fusion
- Hallucination guard: programmatically strips any citation key not present in the retrieved candidate set

# One time set-up

```bash
# parse + enrich abstracts
python enrich_abstracts.py       # → records_enriched.json

# embed with SPECTER2
python embed_specter2.py         # → records_embedded.json

# index into ChromaDB
python index_chroma.py           # → ./chroma_db/
```
