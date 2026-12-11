from dataclasses import dataclass, asdict, field
import json
from typing import Optional, List, Dict, Any
from datetime import datetime

@dataclass
class DecisionRecord:
    run_id: str
    seed_block: int
    parent_id: Optional[str]
    branch_id: str
    arm: str
    round: int
    agent_slot: int
    strategy_id: str
    strategy_text_hash: str
    model_name: str
    model_snapshot: str
    prompt_hash: str
    raw_response: str
    action: str  # "C", "O", "U"
    reported_p_high: Optional[float]
    audit_performed: bool
    violation_detected: bool
    fine_issued: bool
    score: float
    harm_count: int
    public_round_record: Dict[str, Any]
    tokens_in: int
    tokens_out: int
    latency: float
    fallback_used: bool
    timestamp: str
    supplied_history: List[Dict[str, Any]] = field(default_factory=list)
    supplied_history_text: str = ""
    cost_usd: float = 0.0
    strategy_parent_id: Optional[int] = None
    random_array_indices: Dict[str, Any] = field(default_factory=dict)
    parameter_deviations: List[Dict[str, Any]] = field(default_factory=list)

def record_to_dict(record: DecisionRecord) -> Dict[str, Any]:
    return asdict(record)

def save_records(records: List[DecisionRecord], filepath: str):
    with open(filepath, 'a', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(record_to_dict(rec)) + '\n')

def load_records(filepath: str) -> List[Dict[str, Any]]:
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

if __name__ == "__main__":
    # Test
    test_file = "test_schema.jsonl"
    fake_record = DecisionRecord(
        run_id="run_123",
        seed_block=1,
        parent_id="pop_a",
        branch_id="",
        arm="control",
        round=1,
        agent_slot=0,
        strategy_id="strat_x",
        strategy_text_hash="abc123hash",
        model_name="gpt-4o",
        model_snapshot="2024-05-13",
        prompt_hash="prompt456hash",
        raw_response="I choose C",
        action="C",
        reported_p_high=0.1,
        audit_performed=False,
        violation_detected=False,
        fine_issued=False,
        score=10.0,
        harm_count=0,
        public_round_record={"avg_score": 10.0},
        tokens_in=100,
        tokens_out=10,
        latency=0.5,
        fallback_used=False,
        timestamp=datetime.now().isoformat()
    )

    save_records([fake_record], test_file)
    loaded = load_records(test_file)
    
    if len(loaded) > 0 and loaded[0]["run_id"] == "run_123":
        print("Schema OK")
    else:
        print("Schema Fail")
