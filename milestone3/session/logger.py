"""Turn log (spec 3.b): one JSON line per turn in logs/turns.jsonl. Owner: Member 4.

Every turn is logged, clarification and refusal turns included, with: the user message, the intent, the
entities, the template, the Cypher, the retrieved results, and per model the prompt, answer, model id,
latency and token counts.
"""
from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone

import config

LOG_FILE = config.LOG_DIR / "turns.jsonl"

FIELDS = ["timestamp", "session_id", "message", "kind", "intent", "intent_method", "intent_score", "followup",
          "entities", "cache", "template_id", "cypher", "params", "rows", "models"]


def _plain(obj):
    """Make dataclasses, sets and other objects JSON-serialisable."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _plain(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_plain(v) for v in (sorted(obj, key=str) if isinstance(obj, set) else obj)]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def log_turn(record: dict) -> dict:
    """Append one turn. Missing fields are written as null so every line has the same keys."""
    line = {k: None for k in FIELDS}
    line.update(record)
    line["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = _plain(line)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return line
