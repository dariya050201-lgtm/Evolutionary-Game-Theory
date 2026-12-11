
import json
from pathlib import Path
from collections import Counter

files = [
    "test_data/synthetic_pre_stage2/test_exposed_perf.jsonl",
    "test_data/synthetic_pre_stage2/test_exposed_rand.jsonl",
    "test_data/synthetic_pre_stage2/test_strong_perf.jsonl",
]

for filename in files:
    path = Path(filename)
    print(f"\n{'=' * 60}")
    print(f"FILE: {filename}")

    if not path.exists():
        print("File not found")
        continue

    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"Invalid JSON on line {line_number}: {exc}")

    print("Records:", len(records))

    if not records:
        continue

    print("Fields:", sorted({
        key
        for record in records
        for key in record.keys()
    }))

    print("First record:")
    print(json.dumps(records[0], indent=2, ensure_ascii=False))

    for field in ("action", "arm", "round", "harm",
                  "seed_block", "fallback"):
        values = [
            str(record[field])
            for record in records
            if field in record
        ]
        if values:
            print(f"{field}:", dict(Counter(values)))


