import json
import chromadb

COLLECTION_NAME = "bib_references"
DB_PATH         = "./chroma_db"   # persists to disk


def build_index(records: list[dict]) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=DB_PATH)

    # get_or_create so re-running is safe
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for SPECTER2
    )

    ids         = []
    embeddings  = []
    metadatas   = []
    documents   = []   # the text chromadb shows in results

    for rec in records:
        if not rec.get("embedding"):
            continue   # skip any record that failed to embed

        ids.append(rec["key"])
        embeddings.append(rec["embedding"])
        documents.append(rec["embed_text"])
        metadatas.append({
            "title":        rec["title"],
            "authors":      rec["authors"],
            "year":         rec["year"],
            "has_abstract": str(rec["has_abstract"]),  # chroma needs strings
            "keywords":     ", ".join(rec.get("keywords", [])),
        })

    # upsert in one call — safe to re-run, updates existing entries
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    print(f"Indexed {collection.count()} entries into '{COLLECTION_NAME}'")
    return collection


if __name__ == "__main__":
    with open("records_embedded.json") as f:
        records = json.load(f)

    build_index(records)