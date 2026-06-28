from adapters import AutoAdapterModel
from transformers import AutoTokenizer
import torch

def load_query_model():
    """Separate adapter for queries (asymmetric retrieval)."""
    tokenizer = AutoTokenizer.from_pretrained("allenai/specter2_base")
    model     = AutoAdapterModel.from_pretrained("allenai/specter2_base")
    model.load_adapter(
        "allenai/specter2_adhoc_query",
        source="hf",
        load_as="query",
        set_active=True,
    )
    model.eval()
    return tokenizer, model


def embed_query(paragraph: str, tokenizer, model) -> list[float]:
    inputs = tokenizer(
        paragraph, return_tensors="pt", truncation=True, max_length=512
    )
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state[0, 0, :].tolist()