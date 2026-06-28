# BibRAG: Citation assistant for academeic writing
A RAG (Retrieval-Augmented Generation) pipeline that takes a collection of references (.bib) and a text input and returns the most relevant citations for the given text, making the academic writing process faster and grounded in user's own library.

## How it works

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

## Features

- **Structured .bib parsing**: extracts title, abstract, keywords, authors, year per entry
- **Automatic abstract enrichment**: three-stage fallback: DOI lookup → title search → arXiv ID, all via free public APIs
- **Academic embeddings**: uses SPECTER2, trained on citation relationships between papers; asymmetric embedding for bib entries and queries
- **Hybrid search**: combines semantic similarity (SPECTER2) with keyword matching (BM25) via Reciprocal Rank Fusion
- **Hallucination guard**: programmatically strips any citation key not present in the retrieved candidate set

---

## Quickstart

### 1. Clone and setup environment

```bash
git clone https://github.com/shreyansh-a/bibrag.git
cd bibrag

python -m venv .venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Comfigure `.env`

```bash
cp .env.example .env
```
Edit `.env`:
```bash
OPENAI_API_KEY=sk-...
MODEL_NAME=gpt-4o-mini
TOP_K=20
TOP_N=10
RECORDS_PATH=records_embedded.json
DB_PATH=./chroma_db
COLLECTION_NAME=bib_references
```

### 3. Setup the vector store

```bash
# parse + enrich abstracts
python enrich_abstracts.py       # → records_enriched.json

# embed with SPECTER2
python embed_specter2.py         # → records_embedded.json

# index into ChromaDB
python index_chroma.py           # → ./chroma_db/
```
---

## Get citation suggestions

```bash
python pipeline.py
```
Paste any paragraph at the prompt, hit enter on a blank line, and get back ranked citations.

### Demo
The pipeline was tested on the reference list from the PhD thesis *Echoes of infrared universality: Soft theorems and asymptotic symmetries beyond the leading order* (https://inspirehep.net/literature/3063860). The `.bib` file contains 1,629 entries, of which 1,608 were missing abstracts. After running `enrich_abstracts.py`, 1,215 abstracts were successfully retrieved, of which 1,021 were retrieved via Semantic Scholar and 194 via arXiv. The remaining 393 unfound entries are typically older papers not indexed by either service. Test paragraphs on topics related to the thesis were used as input, and the suggested citations were manually verified for relevance. Example run:

```
Paste your paragraph (blank line to submit, 'q' to quit):

Leading soft theorems are tree level exact while subleading soft theorems receive corrections that are exact to one loop order. There corrections diverge logarithmically in the energy of the soft external particle.


── Suggested citations ──
1. @Choi:2024ygx
   - Discusses how subleading soft theorems receive loop corrections and the nature of these corrections, aligning with the claims in the paragraph.
   - S Choi, A Laddha, A Puhm
   - Asymptotic Symmetries for Logarithmic Soft Theorems in Gauge Theory and Gravity

2. @He:2014bga
   - Covers loop corrections to soft theorems, confirming the paragraph's assertion about corrections being exact to one loop order.
   - S He, Y-t Huang, C Wen
   - Loop Corrections to Soft Theorems in Gauge Theories and Gravity

3. @Krishna:2023fxg
   - Derives logarithmic corrections to subleading soft theorems, supporting the claim about corrections diverging logarithmically in energy.
   - H Krishna, B Sahoo
   - Universality of Loop Corrected Soft Theorems in 4d

4. @Campiglia:2019wxe
   - Reviews the subleading soft photon theorems which are key to understanding the context of corrections mentioned in the paragraph.
   - M Campiglia, A Laddha
   - Loop Corrected Soft Photon Theorem as a Ward Identity

5. @Bianchi:2014gla
   - Addresses the relationship between tree-level and loop corrections to soft theorems, relevant to the discussion of exactness at tree level.
   - M Bianchi, S He, Y-t Huang, C Wen
   - More on Soft Theorems: Trees, Loops and Strings

─────────────────────────

Diffeomorphisms that preserve the asymptotic fall-offs of the metric constitute its asymptotic symmetry group. It has been shown that soft theorems can be explained as the Ward identities associated to the asymptotic symmetries.


── Suggested citations ──
1. @Campiglia:2015qka
   - Provides a detailed discussion on the relationship between soft theorems and Ward identities related to asymptotic symmetries, directly supporting the claim made in the paragraph.
   - M Campiglia, A Laddha
   - Asymptotic symmetries of QED and Weinberg's soft photon theorem

2. @Campiglia:2017dpg
   - Discusses the expression of soft factorization theorems as Ward identities of new asymptotic symmetries, relevant to the explanation of soft theorems mentioned in the paragraph.
   - M Campiglia, L Coito, S Mizera
   - Can scalars have asymptotic symmetries?

3. @Agrawal:2025bsy
   - This paper confirms the relationship between soft theorems and conservation laws tied to asymptotic symmetries, reinforcing the claims in the paragraph.
   - S Agrawal, K Nguyen
   - Soft theorems and spontaneous symmetry breaking

4. @Hamada:2017atr
   - Highlights the connection between soft theorems and Ward-Takahashi identities of asymptotic symmetries, which directly relates to the claims about soft theorems made in the paragraph.
   - Y Hamada, S Sugishita
   - Soft pion theorem, asymptotic symmetry and new memory effect

5. @Campiglia:2019wxe
   - Discusses the loop-corrected soft theorem as a Ward identity, contributing to the understanding of soft theorems within the framework of asymptotic symmetries.
   - M Campiglia, A Laddha
   - Loop Corrected Soft Photon Theorem as a Ward Identity

─────────────────────────

There is a corresponding asymptotic symmetry group near the black hole horizon.


── Suggested citations ──
1. @Donnay:2015abr
   - Discusses the asymptotic symmetries generated near black hole horizons, directly supporting the claim of an asymptotic symmetry group.
   - L Donnay, G Giribet, H A Gonzalez, M Pino
   - Supertranslations and Superrotations at the Black Hole Horizon

2. @Koga:2001vq
   - Provides insights into asymptotic symmetries defined on Killing horizons, which relates to the symmetry group discussed in the paragraph.
   - J Koga
   - Asymptotic symmetries on Killing horizons

3. @Carlip:2017xne
   - Explores the enhancement of symmetries near black hole horizons, supporting the existence of a symmetry group as mentioned.
   - S Carlip
   - Black Hole Entropy from Bondi-Metzner-Sachs Symmetry at the Horizon

─────────────────────────

q
```
---

## Windows note

SPECTER2 downloads via HuggingFace Hub, which uses symlinks for caching. On Windows, symlinks require Developer Mode or Administrator privileges. If you see `OSError: [WinError 1314]`:

- Go to **Settings → System → For developers → Developer Mode → On**, or
- Run your terminal as Administrator

The model (~1.5 GB) downloads once and is cached locally. Subsequent runs load from cache instantly.

---


## Configuration reference

All parameters are set in `.env` and loaded via `config.py`.

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI API key to run the LLM |
| `MODEL_NAME` | `gpt-4o-mini` | OpenAI model to use for citation ranking |
| `TOP_K` | `20` | Candidates fetched from each ranker before RRF |
| `TOP_N` | `10` | Final candidates passed to the LLM after fusion |
| `RECORDS_PATH` | `records_embedded.json` | Path to embedded records file |
| `DB_PATH` | `./chroma_db` | ChromaDB persistence directory |
| `COLLECTION_NAME` | `bib_references` | ChromaDB collection name |

---

## Dependencies

| Package | Purpose |
|---|---|
| `bibtexparser` | Parse `.bib` files |
| `requests`, `xmltodict` | Abstract enrichment API calls |
| `torch`, `transformers`, `adapters` | SPECTER2 embedding model |
| `numpy` | Embedding array handling |
| `chromadb` | Local vector store |
| `rank-bm25` | BM25 keyword index |
| `openai` | LLM citation ranking |
| `python-dotenv` | `.env` config loading |
| `tqdm` | Progress bars |

---

## Roadmap

- [ ] Web UI
- [ ] Batch mode: process an entire `.tex` file section by section
- [ ] Export suggestions directly as formatted citation list
- [ ] Support for multiple `.bib` files
- [ ] CrossRef as a fourth abstract enrichment source

---
