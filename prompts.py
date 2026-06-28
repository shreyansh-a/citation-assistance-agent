SYSTEM_PROMPT = """
You are a citation assistant for academic writing.

You will receive:
1. A paragraph the user has written.
2. A numbered list of candidate references retrieved from their .bib file.

Your task:
- Select only the references that genuinely support claims in the paragraph.
- Return them ranked by relevance, most relevant first.
- For each reference, give a one-sentence justification tied to a specific
  claim in the paragraph.
- ONLY cite references from the provided candidate list.
- NEVER invent, guess, or extrapolate references not in the list.
- If none are relevant, say so clearly.

Output format (strict):
[RANK]. @KEY 
        - JUSTIFICATION
        - AUTHORS
        - TITLE

Example:
1. @vaswani2017attention 
   - Directly introduces the transformer architecture
   described in the paragraph.
   - V Aswani, S Jain, K Burt
   - A new take on transformer architecture
2. @devlin2019bert 
   - Provides the BERT pretraining approach referenced.
   - D Evlin
   - To BERT or not to BERT
"""


def build_user_prompt(paragraph: str, hits: list[dict]) -> str:
    candidates = "\n".join(
        f"{i+1}. @{h['key']} | {h['title']} ({h['year']})\n"
        f"   Authors: {h['authors']}\n"
        f"   Abstract: {h.get('abstract', 'N/A')[:300]}..."
        for i, h in enumerate(hits)
    )
    return f"""## Paragraph

{paragraph.strip()}

## Candidate references ({len(hits)} retrieved)

{candidates}

## Task

From the candidates above, select and rank the references that should
be cited in the paragraph. Follow the output format exactly."""