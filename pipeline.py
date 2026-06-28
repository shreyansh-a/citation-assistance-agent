import json
from openai import OpenAI
from prompts       import SYSTEM_PROMPT, build_user_prompt
from query_embed   import load_query_model, embed_query
from hybrid_search import build_bm25_index, hybrid_retrieve
from config        import OPENAI_API_KEY, MODEL_NAME, TOP_K, TOP_N, RECORDS_PATH


class CitationPipeline:
    def __init__(self, records_path: str = RECORDS_PATH):
        print("Loading pipeline...")
        with open(records_path) as f:
            self.records = json.load(f)

        self.by_key = {r["key"]: r for r in self.records}

        self.tokenizer, self.model = load_query_model()
        self.bm25, self.keys = build_bm25_index(self.records)
        self.client = OpenAI(api_key=OPENAI_API_KEY)  # ← changed
        print("Ready.")

    def retrieve(self, paragraph: str) -> list[dict]:
        query_vec = embed_query(paragraph, self.tokenizer, self.model)
        fused     = hybrid_retrieve(
            paragraph, query_vec, self.bm25, self.keys,
            top_k=TOP_K, top_n=TOP_N
        )
        return [self.by_key[key] for key, _ in fused if key in self.by_key]

    def suggest(self, paragraph: str) -> str:
        hits        = self.retrieve(paragraph)
        user_prompt = build_user_prompt(paragraph, hits)

        response = self.client.chat.completions.create(  # ← changed
            model=MODEL_NAME,
            max_tokens=1000,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
        )
        raw_output = response.choices[0].message.content  # ← changed

        retrieved_keys = {h["key"] for h in hits}
        return _filter_hallucinations(raw_output, retrieved_keys)

    def run(self) -> None:
        print("\nPaste your paragraph (blank line to submit, 'q' to quit):\n")
        while True:
            lines = []
            while True:
                line = input()
                if line == "q": return
                if line == "": break
                lines.append(line)
            paragraph = " ".join(lines)
            print("\n── Suggested citations ──")
            print(self.suggest(paragraph))
            print("\n─────────────────────────\n")


def _filter_hallucinations(output: str, valid_keys: set[str]) -> str:
    filtered = []
    for line in output.splitlines():
        if "@" in line:
            key = line.split("@")[1].split()[0].rstrip(".,—")
            if key not in valid_keys:
                continue
        filtered.append(line)
    return "\n".join(filtered)


if __name__ == "__main__":
    pipeline = CitationPipeline()
    pipeline.run()