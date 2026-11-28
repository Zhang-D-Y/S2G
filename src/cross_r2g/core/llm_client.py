"""Offline scripted and OpenAI-compatible LLM transports plus worst-case currency ceiling ledger."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List
import urllib.error
import urllib.request

from .utils import canonical_identity, read_json, require, utc_stamp, write_json

LEDGER_SCHEMA = "s2g.cost-ledger.v1"


class ScriptedTransport:
    """Deterministic offline replay transport for tests and zero-cost smoke runs."""

    live = False

    def __init__(self, items: List[Dict[str, Any]], model: str = "scripted") -> None:
        self.items = list(items)
        self.model = model

    def identity(self) -> Dict[str, Any]:
        return {"transport": "scripted", "model": self.model, "base_url": None, "paid": False}

    def send(self, request: Dict[str, Any]) -> Dict[str, Any]:
        del request
        start = time.monotonic()
        item = self.items.pop(0) if self.items else {"error": "scripted responses exhausted"}
        resp = (
            None
            if "error" in item
            else {
                "id": f"scripted-{len(self.items)}",
                "model": self.model,
                "choices": [{"message": {"content": item["content"]}, "finish_reason": "stop"}],
                "usage": item.get("usage"),
            }
        )
        return {
            "http_status": None if "error" in item else 200,
            "error": item.get("error"),
            "response": resp,
            "elapsed_s": round(time.monotonic() - start, 3),
        }


class OpenAICompatibleTransport:
    """Explicit paid/local HTTP chat-completion transport; credentials remain in environment only."""

    live = True

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.key = os.environ.get(cfg["api_key_env"], "")
        require(self.key, f"missing {cfg['api_key_env']} in environment")
        if cfg.get("model_env"):
            env_model = os.environ.get(cfg["model_env"], cfg["model"])
            require(env_model == cfg["model"], f"environment model {env_model!r} differs from frozen {cfg['model']!r}")

    def identity(self) -> Dict[str, Any]:
        return {
            "transport": "openai_compatible",
            "model": self.cfg["model"],
            "base_url": self.cfg["base_url"],
            "thinking": self.cfg.get("thinking"),
            "paid": True,
        }

    def send(self, request: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(request).encode("utf-8")
        req = urllib.request.Request(
            self.cfg["base_url"].rstrip("/") + "/chat/completions",
            data=body,
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
        )
        rec: Dict[str, Any] = {"http_status": None, "error": None, "response": None}
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.get("timeout_s", 120)) as r:
                rec["http_status"] = r.status
                rec["response"] = json.loads(r.read())
        except urllib.error.HTTPError as e:
            rec["http_status"] = e.code
            rec["error"] = f"HTTP {e.code}: " + e.read().decode(errors="replace")[:500]
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        if rec["error"]:
            rec["error"] = rec["error"].replace(self.key, "[REDACTED]")
        rec["elapsed_s"] = round(time.monotonic() - start, 3)
        return rec


def extract_first_json_object(text: str | None) -> Dict[str, Any] | None:
    if not text:
        return None
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text, i)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    return None


class CurrencyLedger:
    """Worst-case pre-request cost reservation and post-request settlement."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        require(read_json(self.path).get("schema") == LEDGER_SCHEMA, "not a valid cost ledger")

    @classmethod
    def create(cls, path: str | Path, ceiling: float, pricing: Dict[str, Any]) -> "CurrencyLedger":
        for k in ("currency", "input_cache_miss", "input_cache_hit", "output", "per_tokens", "overhead_tokens"):
            require(k in pricing, f"pricing missing {k}")
        require(ceiling > 0, "ceiling must be positive")
        require(not Path(path).exists(), "cost ledger already exists")
        write_json(path, {"schema": LEDGER_SCHEMA, "ceiling": ceiling, "pricing": pricing, "entries": {}, "created_at": utc_stamp()})
        return cls(path)

    @contextmanager
    def _locked(self):
        with self.path.with_suffix(".lock").open("a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            data = read_json(self.path)
            yield data
            write_json(self.path, data)

    @staticmethod
    def committed(data: Dict[str, Any]) -> float:
        return round(
            sum(e["actual"] if e["status"] == "SETTLED" else e["reserved"] for e in data["entries"].values()),
            6,
        )

    @staticmethod
    def worst_case(pricing: Dict[str, Any], input_bytes: int, max_tokens: int, attempts: int) -> float:
        per = (input_bytes + pricing["overhead_tokens"]) * pricing["input_cache_miss"] + max_tokens * pricing["output"]
        return round(per * attempts / pricing["per_tokens"], 6)

    def reserve(self, request_id: str, input_bytes: int, max_tokens: int, attempts: int, owner: str) -> Dict[str, Any]:
        with self._locked() as data:
            if request_id in data["entries"]:
                return data["entries"][request_id]
            worst = self.worst_case(data["pricing"], input_bytes, max_tokens, attempts)
            require(
                self.committed(data) + worst <= data["ceiling"] + 1e-12,
                f"currency ceiling exceeded: {self.committed(data)} + {worst} > {data['ceiling']}",
            )
            entry = {
                "status": "RESERVED",
                "reserved": worst,
                "actual": None,
                "owner": owner,
                "input_bytes": input_bytes,
                "reserved_at": utc_stamp(),
            }
            data["entries"][request_id] = entry
            return entry
