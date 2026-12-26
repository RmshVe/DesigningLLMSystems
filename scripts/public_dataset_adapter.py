"""
Public dataset adapter.

Use this script after downloading real HotpotQA/RAGTruth JSON/JSONL files.
It converts them into an evaluation-ready schema. This script does not download data.

Expected usage:
python scripts/public_dataset_adapter.py --dataset hotpotqa --input path/to/hotpot_dev.json --output data/hotpotqa_eval_ready.csv
python scripts/public_dataset_adapter.py --dataset ragtruth --input path/to/ragtruth.jsonl --output data/ragtruth_eval_ready.csv
"""
import argparse, json
import pandas as pd
from pathlib import Path

def load_json_or_jsonl(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict) and "data" in data:
        return data["data"]
    if isinstance(data, list):
        return data
    return [data]

def convert_hotpotqa(records):
    rows = []
    for i, r in enumerate(records, 1):
        rows.append({
            "example_id": r.get("_id", f"hotpot_{i:05d}"),
            "dataset": "HotpotQA",
            "question": r.get("question", ""),
            "answer": r.get("answer", ""),
            "expected_route": "Retrieval Required",
            "supporting_facts": json.dumps(r.get("supporting_facts", [])),
            "context": json.dumps(r.get("context", [])),
            "metric_focus": "evidence_recall_and_grounded_answer"
        })
    return pd.DataFrame(rows)

def convert_ragtruth(records):
    rows = []
    for i, r in enumerate(records, 1):
        question = r.get("question") or r.get("prompt") or r.get("query") or ""
        response = r.get("response") or r.get("generated_response") or r.get("answer") or ""
        label = r.get("label") or r.get("hallucination") or r.get("is_hallucinated") or ""
        rows.append({
            "example_id": r.get("id", f"ragtruth_{i:05d}"),
            "dataset": "RAGTruth",
            "question": question,
            "generated_response": response,
            "annotation_label": label,
            "expected_route": "Comparison/Fallback",
            "metric_focus": "unsupported_detection_and_fallback"
        })
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hotpotqa","ragtruth"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    records = load_json_or_jsonl(args.input)
    df = convert_hotpotqa(records) if args.dataset == "hotpotqa" else convert_ragtruth(records)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")

if __name__ == "__main__":
    main()
