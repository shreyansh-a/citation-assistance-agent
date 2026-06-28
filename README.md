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

