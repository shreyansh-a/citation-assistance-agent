import json
from rank_bm25 import BM25Okapi
import chromadb

DB_PATH         = "./chroma_db"
COLLECTION_NAME = "bib_references"
K               = 60   # RRF constant — don't change unless you have a reason


def build_bm25_index(records: list[dict]):
    """Tokenise embed_text for BM25. Run once at startup."""
    corpus = [r["embed_text"].lower().split() for r in records]
    bm25   = BM25Okapi(corpus)
    keys   = [r["key"] for r in records]
    return bm25, keys


def bm25_ranked(query: str, bm25: BM25Okapi, keys: list[str], top_k: int) -> list[str]:
    """Return top-k bib keys ranked by BM25 score."""
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [keys[i] for i in ranked[:top_k]]


def semantic_ranked(query_vec: list[float], top_k: int) -> list[str]:
    """Return top-k bib keys ranked by SPECTER2 cosine similarity."""
    client     = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(COLLECTION_NAME)
    results    = collection.query(
        query_embeddings=[query_vec], n_results=top_k, include=["distances"]
    )
    return results["ids"][0]   # already ranked by distance


def reciprocal_rank_fusion(
    *ranked_lists: list[str],
    k: int = K,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """
    Fuse any number of ranked lists with RRF.
    Returns [(key, score), ...] sorted descending.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused[:top_n]


def hybrid_retrieve(
    paragraph: str,
    query_vec: list[float],
    bm25: BM25Okapi,
    keys: list[str],
    top_k: int = 20,   # fetch more from each, fuse down to top_n
    top_n: int = 10,
) -> list[tuple[str, float]]:
    sem_ranks = semantic_ranked(query_vec, top_k)
    bm25_ranks = bm25_ranked(paragraph, bm25, keys, top_k)
    return reciprocal_rank_fusion(sem_ranks, bm25_ranks, top_n=top_n)


# ── usage ──
if __name__ == "__main__":
    from query_embed import load_query_model, embed_query

    with open("records_embedded.json") as f:
        records = json.load(f)

    bm25, keys = build_bm25_index(records)
    tokenizer, model = load_query_model()

    paragraph = """
    In QFT, Ward identities associated with symmetries place constraints 
    on the S-matrix; Strominger’s work showed that the Ward identities for 
    asymptotic symmetries reproduce precisely the known soft theorems. 
    This unification has since become a cornerstone of the rapidly developing 
    program known as celestial holography.
    """

    query_vec = embed_query(paragraph, tokenizer, model)
    results   = hybrid_retrieve(paragraph, query_vec, bm25, keys)

    print("\nHybrid results (RRF):")
    for rank, (key, score) in enumerate(results, 1):
        print(f"  {rank}. {key:30s}  rrf={score:.4f}")