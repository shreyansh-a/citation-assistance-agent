import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
# tells huggingface to copy files instead of symlinking
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import json
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

MODEL_NAME = "allenai/specter2_base"
ADAPTER    = "allenai/specter2"  # proximity adapter (best for retrieval)
BATCH_SIZE = 8                    # reduce to 4 if you run out of memory


def load_model():
    print("Loading SPECTER2...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoAdapterModel.from_pretrained(MODEL_NAME)

    # load the retrieval adapter and activate it
    model.load_adapter(ADAPTER, source="hf", load_as="specter2", set_active=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    print(f"Running on {device}")
    return tokenizer, model, device


def embed_batch(texts: list[str], tokenizer, model, device) -> np.ndarray:
    """Embed a batch of strings. Returns (n, 768) float32 array."""
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        output = model(**inputs)

    # CLS token = paper-level representation
    embeddings = output.last_hidden_state[:, 0, :]
    return embeddings.cpu().numpy().astype(np.float32)


def embed_records(records: list[dict]) -> list[dict]:
    """Add an 'embedding' list to every record."""
    tokenizer, model, device = load_model()
    texts = [r["embed_text"] for r in records]

    all_embeddings = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        batch = texts[i : i + BATCH_SIZE]
        vecs  = embed_batch(batch, tokenizer, model, device)
        all_embeddings.extend(vecs.tolist())

    for rec, emb in zip(records, all_embeddings):
        rec["embedding"] = emb  # list of 768 floats

    return records


if __name__ == "__main__":
    with open("records_enriched.json") as f:
        records = json.load(f)

    records = embed_records(records)

    with open("records_embedded.json", "w") as f:
        json.dump(records, f)

    print(f"Saved {len(records)} embedded records.")