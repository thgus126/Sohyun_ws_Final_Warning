"""Communication and MEC research adapters for immutable perception output."""

from .contract import EDGE_SCHEMA_ID, load_jsonl, validate_edge_record

__all__ = ["EDGE_SCHEMA_ID", "load_jsonl", "validate_edge_record"]
