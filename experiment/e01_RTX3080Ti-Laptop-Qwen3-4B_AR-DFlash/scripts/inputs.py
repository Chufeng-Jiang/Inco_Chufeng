"""Rebuild the fixed, synthetic English workload offline."""
from pathlib import Path
import json
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
tok = Tokenizer.from_file(str(ROOT / "data/models/Qwen3-4B/tokenizer.json"))
def encode(text):
    return tok.encode(text, add_special_tokens=False).ids

def build():
    result = {}
    for key in "AB":
        source = ROOT / f"data/prompts/field-notes-{key.lower()}.txt"
        background, marker, question = source.read_text(encoding="utf-8").partition("\nEnd of notes.\n")
        if not marker or not question:
            raise ValueError(f"Missing question in {source}")
        context = encode(background)
        tail = encode(marker + question)
        for n in (512, 2048):
            ids = context[:n-len(tail)] + tail
            assert len(ids) == n
            result[f"{n}{key}"] = ids
    return json.dumps(result, indent=1) + "\n"

if __name__ == "__main__":
    path = ROOT / "data/prompts/qwen3-4b-field-notes.json"
    content = build()
    if path.exists():
        if path.read_text() != content:
            raise SystemExit("Existing input differs; refusing to overwrite")
    else:
        with path.open("x") as f:
            f.write(content)
    print("Verified 512A, 512B, 2048A, 2048B")
