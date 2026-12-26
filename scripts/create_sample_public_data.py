"""
Create tiny sample HotpotQA/RAGTruth-like files to test the public validation runner.

This is only for verifying that scripts run end-to-end. For paper results, use
real downloaded HotpotQA/RAGTruth files.
"""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
raw = root / "data" / "public_raw"
raw.mkdir(parents=True, exist_ok=True)

hotpot = [
    {
        "_id": f"sample_hotpot_{i}",
        "question": f"Which supporting facts are needed to answer engineering education query {i}?",
        "answer": "supporting fact answer",
        "context": [["DocA", ["Sentence one.", "Sentence two."]], ["DocB", ["Sentence three."]]],
        "supporting_facts": [["DocA", 0], ["DocB", 0]]
    }
    for i in range(1, 21)
]

ragtruth = [
    {
        "id": f"sample_ragtruth_{i}",
        "question": f"Is this RAG response supported for query {i}?",
        "generated_response": "A generated response with possible support or unsupported content.",
        "label": "unsupported" if i % 2 == 0 else "supported"
    }
    for i in range(1, 21)
]

(raw / "sample_hotpotqa.json").write_text(json.dumps(hotpot, indent=2), encoding="utf-8")
with (raw / "sample_ragtruth.jsonl").open("w", encoding="utf-8") as f:
    for row in ragtruth:
        f.write(json.dumps(row) + "\n")

print(f"Wrote {raw / 'sample_hotpotqa.json'}")
print(f"Wrote {raw / 'sample_ragtruth.jsonl'}")
