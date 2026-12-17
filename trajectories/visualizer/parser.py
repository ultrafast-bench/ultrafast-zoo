#!/usr/bin/env python3
"""Unified parser & analyzer for all Ultrafast-Zoo and Ultrafast-Bench trajectories.

Supports all 8 archived formats in `trajectories/index.json` plus plain/gzipped
local trajectory files produced by `ufb run`:
  - atif-json
  - antigravity-jsonl
  - dsh-jsonl / dsh-command-log
  - kimi-wire-jsonl
  - qwen-chat-jsonl
  - claude-session-jsonl
  - mimo-jsonl

Pure Python stdlib — zero external dependencies.
"""
from __future__ import annotations

import gzip
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


STARTER_MS = 6.42
HUMAN_HYBRID_MS = 3.36

# Palette aligned with ultrafast-bench.github.io
MODEL_COLORS = {
    "fable-5.2-high": "#D97757",
    "gpt-6.2-astra-high": "#10A37F",
    "gpt-6.2-sol-high": "#0B7A5E",
    "gemini-4-neon-xhigh": "#4285F4",
    "gemini-4-carbon-high": "#1A5FD0",
    "opus-5.5-high": "#A8502F",
    "deepseek-v4.1-flash-max": "#4D6BFE",
    "deepseek-v4.1-flash-no-skill-max": "#7C8CE0",
    "deepseek-v4.1-flash-1214-max": "#2563EB",
    "kimi-k3.1-pro-default": "#1783FF",
    "hy4-max": "#0052D9",
    "amazon-ergo-max": "#D97706",
    "mimo-v2.6-pro-default": "#E07A2E",
    "glm-5.4-default": "#4B5563",
    "qwen-4-max-default": "#6D4AFF",
    "minimax-m4-default": "#C2416A",
    "gpt-6.3-astra-high-seg1": "#0EA5E9",
    "gpt-6.3-astra-high-seg2": "#0284C7",
    "gpt-6.3-astra-high-seg3": "#0369A1",
}

FALLBACK_COLORS = [
    "#1557E6", "#0F766E", "#D97757", "#6D4AFF", "#B45309",
    "#0369A1", "#BE185D", "#4F46E5", "#047857", "#475569",
]

# Extract plausible per-round decode latencies (2.40 - 6.60 ms) from A/B & self-check logs
_ROW_1242_RE = re.compile(r"\|\s*1242\s*\|([^\n]+)")
_ROW_FLOAT_RE = re.compile(r"(?<![+\-%])\b([2-6]\.\d{2,4})\b(?!\s*%)")
_MS_PATTERNS = [
    # dev/ab.py / graph_profile.py / run_all.sh tables: "| 1242 | 6.4132 | 5.2466 |"
    _ROW_1242_RE,
    re.compile(r"(?:1242|round_ms_1242|median|round)\s*[:=]\s*([2-6]\.\d{2,4})\s*(?:ms)?\b", re.IGNORECASE),
    re.compile(r"\b([2-6]\.\d{2,3})\s*ms(?:/round|/rd|\s*\()", re.IGNORECASE),
    re.compile(r"\b([2-6]\.\d{3})\s*ms\b"),
]

_VERIFY_RE = re.compile(
    r"(?:run_all\.sh|fast_gate\.py|dev/ab\.py|ab\.py|handoff_ab\.py|trust_check\.py|pytest|unittest|run_suite)",
    re.IGNORECASE,
)
_ANALYZE_RE = re.compile(
    r"(?:graph_profile\.py|block_bench\.py|sol\.py|ncu\b|nsys\b|nvidia-smi|profile|objdump|cuobjdump|ptxas)",
    re.IGNORECASE,
)
_WAIT_RE = re.compile(r"(?:\bsleep\b|wait|tail\s+-f|ps\s+aux|pgrep|watch\b|status)", re.IGNORECASE)
_EDIT_CMD_RE = re.compile(
    r"(?:apply_patch|cat\s*<<|python3?\s+-c.*write_text|sed\s+-i|tee\s+|git\s+commit|git\s+checkout|git\s+apply|cp\s+)",
    re.IGNORECASE,
)
_READ_CMD_RE = re.compile(
    r"(?:\bcat\b|\bhead\b|\btail\b|\bsed\s+-n|\bgrep\b|\brg\b|\bls\b|\bfind\b|\bgit\s+(?:log|status|diff|show)\b|\bnl\b)",
    re.IGNORECASE,
)


def _parse_iso_ts(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return v / 1000.0 if v > 1e12 else v
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            if s.isdigit():
                v = float(s)
                return v / 1000.0 if v > 1e12 else v
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            return None
    return None


def _clip(text: Any, limit: int = 8000) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False, indent=2)
        except Exception:
            text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit:,} chars]"


def _classify_tool(tool: str, cmd: str, output: str = "") -> str:
    t = (tool or "").lower()
    c = cmd or ""
    if t in ("read", "read_file", "view_file", "view_file_outline", "view_code_item", "glob", "grep", "grep_search", "find_by_name", "list_dir"):
        return "read"
    if t in ("edit", "write", "write_file", "write_to_file", "edit_file", "replace_file_content", "multi_replace_file_content", "apply_patch", "notebookedit"):
        return "edit"
    if t in ("command_status", "taskoutput", "waitfor", "sleep"):
        return "wait"
    if t in ("todolist", "task", "tasklist", "update_steps", "update_focus"):
        return "analyze"
    # Shell / bash / exec commands classified by command content
    if _VERIFY_RE.search(c):
        return "verify"
    if _ANALYZE_RE.search(c):
        return "analyze"
    if _EDIT_CMD_RE.search(c):
        return "edit"
    if _WAIT_RE.search(c) and not _READ_CMD_RE.search(c):
        return "wait"
    if _READ_CMD_RE.search(c):
        return "read"
    if _VERIFY_RE.search(output[:500]):
        return "verify"
    return "analyze"


def _extract_ms_values(cmd: str, output: str) -> List[float]:
    if not output:
        return []
    # Skip theoretical SOL lower-bound reports so they are not mistaken for measured rounds
    if "sol.py" in cmd.lower() and not _VERIFY_RE.search(cmd):
        return []
    if not (_VERIFY_RE.search(cmd) or _ANALYZE_RE.search(cmd) or "1242" in output or "ms/round" in output.lower() or "round_ms" in output.lower() or "median" in output.lower()):
        return []
    vals: List[float] = []
    # Prefer explicit 1242 table rows first (capture all candidate columns on the row, not just base)
    for row_body in _ROW_1242_RE.findall(output):
        for s in _ROW_FLOAT_RE.findall(row_body):
            v = float(s)
            if 2.6 <= v <= 6.6:
                vals.append(round(v, 3))
    if vals:
        seen = set()
        out = [v for v in vals if not (v in seen or seen.add(v))]
        return out[:12]
    for rx in _MS_PATTERNS[1:]:
        for s in rx.findall(output):
            try:
                v = float(s)
            except ValueError:
                continue
            if 2.6 <= v <= 6.55:
                vals.append(round(v, 3))
        if vals:
            break
    seen = set()
    out = []
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out[:12]


def _short_title(kind: str, tool: str, inp: str, text: str) -> str:
    if kind == "tool":
        first = ""
        if inp:
            for ln in inp.splitlines():
                s = ln.strip()
                if s and not s.startswith("{") and not s.startswith("}"):
                    first = s
                    break
            if not first:
                first = inp.strip().replace("\n", " ")
        label = f"{tool}: {first}" if first else (tool or "tool")
        return label[:110] + ("…" if len(label) > 110 else "")
    body = (text or "").strip().replace("\n", " ")
    if not body:
        return kind.capitalize()
    return body[:110] + ("…" if len(body) > 110 else "")


def _format_tool_input(args: Any) -> str:
    if args is None:
        return ""
    if isinstance(args, str):
        return args
    if isinstance(args, dict):
        for k in ("command", "CommandLine", "cmd", "input", "file_path", "path", "Path", "TargetFile"):
            if k in args and isinstance(args[k], str) and args[k].strip():
                extra = {ek: ev for ek, ev in args.items() if ek != k}
                if not extra or len(str(extra)) < 12:
                    return args[k]
                return args[k] + "\n\n" + json.dumps(extra, ensure_ascii=False, indent=2)
        return json.dumps(args, ensure_ascii=False, indent=2)
    return str(args)


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("rt", encoding="utf-8", errors="replace")


def detect_format(path: Path) -> str:
    with _open_text(path) as f:
        first = ""
        for ln in f:
            if ln.strip():
                first = ln.strip()
                break
    if not first:
        return "unknown"
    try:
        obj = json.loads(first)
    except Exception:
        # Multi-line pretty JSON (likely atif-json)
        return "atif-json"
    if isinstance(obj, dict):
        if "steps" in obj and "schema_version" in obj:
            return "atif-json"
        if obj.get("event") in ("init", "step_update"):
            return "antigravity-jsonl"
        if obj.get("type") == "metadata" and "protocol_version" in obj:
            return "kimi-wire-jsonl"
        if obj.get("type") in ("session_meta", "turn_context", "response_item", "token_usage_record"):
            return "codex-rollout-jsonl"
        if obj.get("type") in ("session", "status", "thinking", "tool_call", "tool_result"):
            return "dsh-jsonl"
        if obj.get("type") in ("queue-operation", "attachment", "atis-latch") or "permissionMode" in obj:
            return "claude-session-jsonl"
        if obj.get("type") in ("step_start", "tool_use", "step_finish") and "part" in obj:
            return "mimo-jsonl"
        if "provenance" in obj or "executionContext" in obj:
            return "qwen-chat-jsonl"
    return "dsh-jsonl"


def _parse_atif(path: Path) -> List[Dict[str, Any]]:
    with _open_text(path) as f:
        obj = json.load(f)
    events: List[Dict[str, Any]] = []
    for s in obj.get("steps", []):
        src = s.get("source", "agent")
        ts = _parse_iso_ts(s.get("timestamp"))
        ts_str = str(s.get("timestamp") or "")
        msg = s.get("message") or ""
        reasoning = s.get("reasoning_content") or ""
        if reasoning:
            events.append({
                "kind": "thinking", "category": "think", "ts": ts, "timestamp": ts_str,
                "tool": "", "input": "", "output": "", "text": _clip(reasoning, 6000),
            })
        tcalls = s.get("tool_calls") or []
        obs_map: Dict[str, str] = {}
        obs = s.get("observation") or {}
        for r in (obs.get("results") or []):
            cid = str(r.get("source_call_id") or "")
            obs_map[cid] = _clip(r.get("content") or "", 6000)
        if msg and not tcalls:
            k = "system" if src == "system" else ("user" if src == "user" else "assistant")
            events.append({
                "kind": k, "category": "other", "ts": ts, "timestamp": ts_str,
                "tool": "", "input": "", "output": "", "text": _clip(msg, 6000),
            })
        elif msg and tcalls:
            events.append({
                "kind": "assistant", "category": "think", "ts": ts, "timestamp": ts_str,
                "tool": "", "input": "", "output": "", "text": _clip(msg, 4000),
            })
        for tc in tcalls:
            fn = str(tc.get("function_name") or tc.get("name") or "tool")
            cid = str(tc.get("tool_call_id") or "")
            inp = _clip(_format_tool_input(tc.get("arguments")), 4000)
            out = obs_map.get(cid, "")
            cat = _classify_tool(fn, inp, out)
            events.append({
                "kind": "tool", "category": cat, "ts": ts, "timestamp": ts_str,
                "tool": fn, "input": inp, "output": out, "text": "",
            })
    return events


def _parse_antigravity(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    cum_s = 0.0
    with _open_text(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            if obj.get("event") != "step_update":
                continue
            su = obj.get("step_update") or {}
            if su.get("state") not in ("DONE", "ERROR"):
                continue
            dur = float(su.get("duration_seconds") or 0.0)
            cum_s += max(0.0, dur)
            stype = su.get("step_type")
            if stype == "tool":
                tinfo = su.get("tool_info") or {}
                fn = str(su.get("tool_name") or tinfo.get("name") or "tool")
                inp = _clip(_format_tool_input(tinfo.get("parameters")), 4000)
                out = _clip(tinfo.get("output") or tinfo.get("error") or "", 6000)
                cat = _classify_tool(fn, inp, out)
                events.append({
                    "kind": "tool", "category": cat, "ts": cum_s, "timestamp": f"+{cum_s/3600:.2f}h",
                    "tool": fn, "input": inp, "output": out, "text": "", "duration_s": round(dur, 2),
                })
            elif stype == "agent_response":
                txt = su.get("text") or su.get("response") or ""
                usage = su.get("usage") or {}
                if not txt and usage:
                    txt = f"Model response (out={usage.get('output_tokens', 0)} tok, think={usage.get('thinking_tokens', 0)} tok, {dur:.1f}s)"
                events.append({
                    "kind": "assistant", "category": "think", "ts": cum_s, "timestamp": f"+{cum_s/3600:.2f}h",
                    "tool": "", "input": "", "output": "", "text": _clip(txt, 5000), "duration_s": round(dur, 2),
                })
            elif stype in ("user_input", "system_message"):
                txt = su.get("text") or su.get("message") or ""
                if txt:
                    events.append({
                        "kind": "user" if stype == "user_input" else "system", "category": "other",
                        "ts": cum_s, "timestamp": f"+{cum_s/3600:.2f}h",
                        "tool": "", "input": "", "output": "", "text": _clip(txt, 5000),
                    })
    return events


def _parse_dsh(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    pending_calls: Dict[str, Dict[str, Any]] = {}
    with _open_text(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            typ = obj.get("type")
            ts = _parse_iso_ts(obj.get("timestamp"))
            ts_str = str(obj.get("timestamp") or "")
            if typ == "thinking":
                txt = obj.get("text") or ""
                if txt:
                    events.append({
                        "kind": "thinking", "category": "think", "ts": ts, "timestamp": ts_str,
                        "tool": "", "input": "", "output": "", "text": _clip(txt, 5000),
                    })
            elif typ in ("text", "final"):
                txt = obj.get("text") or ""
                if txt:
                    events.append({
                        "kind": "assistant", "category": "other", "ts": ts, "timestamp": ts_str,
                        "tool": "", "input": "", "output": "", "text": _clip(txt, 5000),
                    })
            elif typ == "tool_call":
                cid = str(obj.get("callId") or "")
                fn = str(obj.get("tool") or "bash")
                inp = _clip(_format_tool_input(obj.get("input")), 4000)
                ev = {
                    "kind": "tool", "category": _classify_tool(fn, inp, ""), "ts": ts, "timestamp": ts_str,
                    "tool": fn, "input": inp, "output": "", "text": "",
                }
                events.append(ev)
                if cid:
                    pending_calls[cid] = ev
            elif typ == "tool_result":
                cid = str(obj.get("callId") or "")
                out = _clip(obj.get("result") or obj.get("output") or "", 6000)
                if cid and cid in pending_calls:
                    ev = pending_calls.pop(cid)
                    ev["output"] = out
                    ev["category"] = _classify_tool(ev["tool"], ev["input"], out)
    return events


def _parse_kimi(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    pending: Dict[str, Dict[str, Any]] = {}
    with _open_text(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            ts = _parse_iso_ts(obj.get("time"))
            ts_str = datetime.utcfromtimestamp(ts).strftime("%H:%M:%S") if ts else ""
            if obj.get("type") == "turn.prompt":
                parts = obj.get("input") or []
                txt = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
                if txt:
                    events.append({
                        "kind": "user", "category": "other", "ts": ts, "timestamp": ts_str,
                        "tool": "", "input": "", "output": "", "text": _clip(txt, 5000),
                    })
                continue
            if obj.get("type") != "context.append_loop_event":
                continue
            ev = obj.get("event") or {}
            et = ev.get("type")
            if et == "content.part":
                part = ev.get("part") or {}
                if part.get("type") == "think" and part.get("think"):
                    events.append({
                        "kind": "thinking", "category": "think", "ts": ts, "timestamp": ts_str,
                        "tool": "", "input": "", "output": "", "text": _clip(part["think"], 5000),
                    })
                elif part.get("text"):
                    events.append({
                        "kind": "assistant", "category": "other", "ts": ts, "timestamp": ts_str,
                        "tool": "", "input": "", "output": "", "text": _clip(part["text"], 5000),
                    })
            elif et == "tool.call":
                cid = str(ev.get("toolCallId") or "")
                fn = str(ev.get("name") or "tool")
                inp = _clip(_format_tool_input(ev.get("args")), 4000)
                rec = {
                    "kind": "tool", "category": _classify_tool(fn, inp, ""), "ts": ts, "timestamp": ts_str,
                    "tool": fn, "input": inp, "output": "", "text": "",
                }
                events.append(rec)
                if cid:
                    pending[cid] = rec
            elif et == "tool.result":
                cid = str(ev.get("toolCallId") or "")
                res = ev.get("result") or {}
                out = _clip(res.get("output") if isinstance(res, dict) else res, 6000)
                if cid and cid in pending:
                    rec = pending.pop(cid)
                    rec["output"] = out
                    rec["category"] = _classify_tool(rec["tool"], rec["input"], out)
    return events


def _parse_qwen(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    pending: Dict[str, Dict[str, Any]] = {}
    with _open_text(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            typ = obj.get("type")
            ts = _parse_iso_ts(obj.get("timestamp"))
            ts_str = str(obj.get("timestamp") or "")
            msg = obj.get("message") or {}
            parts = msg.get("parts") or []
            if typ == "user":
                txt = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
                if txt:
                    events.append({
                        "kind": "user", "category": "other", "ts": ts, "timestamp": ts_str,
                        "tool": "", "input": "", "output": "", "text": _clip(txt, 5000),
                    })
            elif typ == "assistant":
                for p in parts:
                    if not isinstance(p, dict):
                        continue
                    if p.get("thought") and p.get("text"):
                        events.append({
                            "kind": "thinking", "category": "think", "ts": ts, "timestamp": ts_str,
                            "tool": "", "input": "", "output": "", "text": _clip(p["text"], 5000),
                        })
                    elif p.get("text"):
                        events.append({
                            "kind": "assistant", "category": "other", "ts": ts, "timestamp": ts_str,
                            "tool": "", "input": "", "output": "", "text": _clip(p["text"], 5000),
                        })
                    elif p.get("functionCall"):
                        fc = p["functionCall"]
                        cid = str(fc.get("id") or "")
                        fn = str(fc.get("name") or "tool")
                        inp = _clip(_format_tool_input(fc.get("args")), 4000)
                        rec = {
                            "kind": "tool", "category": _classify_tool(fn, inp, ""), "ts": ts, "timestamp": ts_str,
                            "tool": fn, "input": inp, "output": "", "text": "",
                        }
                        events.append(rec)
                        if cid:
                            pending[cid] = rec
            elif typ == "tool_result":
                for p in parts:
                    if isinstance(p, dict) and p.get("functionResponse"):
                        fr = p["functionResponse"]
                        cid = str(fr.get("id") or "")
                        resp = fr.get("response") or {}
                        out = _clip(resp.get("output") if isinstance(resp, dict) and "output" in resp else resp, 6000)
                        if cid and cid in pending:
                            rec = pending.pop(cid)
                            rec["output"] = out
                            rec["category"] = _classify_tool(rec["tool"], rec["input"], out)
    return events


def _parse_claude_session(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    pending: Dict[str, Dict[str, Any]] = {}
    with _open_text(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            typ = obj.get("type")
            ts = _parse_iso_ts(obj.get("timestamp"))
            ts_str = str(obj.get("timestamp") or "")
            msg = obj.get("message") or {}
            content = msg.get("content")
            if typ == "user":
                if isinstance(content, str) and content.strip():
                    events.append({
                        "kind": "user", "category": "other", "ts": ts, "timestamp": ts_str,
                        "tool": "", "input": "", "output": "", "text": _clip(content, 5000),
                    })
                elif isinstance(content, list):
                    for blk in content:
                        if not isinstance(blk, dict):
                            continue
                        if blk.get("type") == "tool_result":
                            cid = str(blk.get("tool_use_id") or "")
                            out = _clip(blk.get("content") or "", 6000)
                            if cid and cid in pending:
                                rec = pending.pop(cid)
                                rec["output"] = out
                                rec["category"] = _classify_tool(rec["tool"], rec["input"], out)
                        elif blk.get("type") == "text" and blk.get("text"):
                            events.append({
                                "kind": "user", "category": "other", "ts": ts, "timestamp": ts_str,
                                "tool": "", "input": "", "output": "", "text": _clip(blk["text"], 5000),
                            })
            elif typ == "assistant" and isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "thinking" and blk.get("thinking"):
                        events.append({
                            "kind": "thinking", "category": "think", "ts": ts, "timestamp": ts_str,
                            "tool": "", "input": "", "output": "", "text": _clip(blk["thinking"], 5000),
                        })
                    elif bt == "text" and blk.get("text"):
                        events.append({
                            "kind": "assistant", "category": "other", "ts": ts, "timestamp": ts_str,
                            "tool": "", "input": "", "output": "", "text": _clip(blk["text"], 5000),
                        })
                    elif bt == "tool_use":
                        cid = str(blk.get("id") or "")
                        fn = str(blk.get("name") or "tool")
                        inp = _clip(_format_tool_input(blk.get("input")), 4000)
                        rec = {
                            "kind": "tool", "category": _classify_tool(fn, inp, ""), "ts": ts, "timestamp": ts_str,
                            "tool": fn, "input": inp, "output": "", "text": "",
                        }
                        events.append(rec)
                        if cid:
                            pending[cid] = rec
    return events


def _parse_mimo(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    seen_calls: Dict[str, Dict[str, Any]] = {}
    with _open_text(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            typ = obj.get("type")
            ts = _parse_iso_ts(obj.get("timestamp"))
            ts_str = datetime.utcfromtimestamp(ts).strftime("%H:%M:%S") if ts else ""
            part = obj.get("part") or {}
            if typ == "text" and part.get("text"):
                events.append({
                    "kind": "assistant", "category": "other", "ts": ts, "timestamp": ts_str,
                    "tool": "", "input": "", "output": "", "text": _clip(part["text"], 5000),
                })
            elif typ == "tool_use":
                cid = str(part.get("callID") or "")
                fn = str(part.get("tool") or "tool")
                st = part.get("state") or {}
                inp = _clip(_format_tool_input(st.get("input")), 4000)
                out = _clip(st.get("output") or "", 6000)
                if cid and cid in seen_calls:
                    rec = seen_calls[cid]
                    if inp and not rec["input"]:
                        rec["input"] = inp
                    if out:
                        rec["output"] = out
                    rec["category"] = _classify_tool(rec["tool"], rec["input"], rec["output"])
                else:
                    rec = {
                        "kind": "tool", "category": _classify_tool(fn, inp, out), "ts": ts, "timestamp": ts_str,
                        "tool": fn, "input": inp, "output": out, "text": "",
                    }
                    events.append(rec)
                    if cid:
                        seen_calls[cid] = rec
    return events


def _parse_codex_rollout(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    pending: Dict[str, Dict[str, Any]] = {}
    with _open_text(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            if obj.get("type") != "response_item":
                continue
            pay = obj.get("payload") or {}
            pt = pay.get("type")
            ts = _parse_iso_ts(obj.get("timestamp"))
            ts_str = str(obj.get("timestamp") or "")
            if pt == "message":
                role = str(pay.get("role") or "assistant")
                parts = []
                for c in (pay.get("content") or []):
                    if isinstance(c, dict) and c.get("text"):
                        parts.append(str(c["text"]))
                    elif isinstance(c, str):
                        parts.append(c)
                txt = "\n".join(parts).strip()
                if not txt:
                    continue
                kind = "system" if role in ("developer", "system") else ("user" if role == "user" else "assistant")
                events.append({
                    "kind": kind, "category": "other", "ts": ts, "timestamp": ts_str,
                    "tool": "", "input": "", "output": "", "text": _clip(txt, 5000),
                })
            elif pt == "reasoning":
                parts = [str(s.get("text") or s) for s in (pay.get("summary") or []) if s]
                txt = "\n".join(p for p in parts if p.strip())
                if txt:
                    events.append({
                        "kind": "thinking", "category": "think", "ts": ts, "timestamp": ts_str,
                        "tool": "", "input": "", "output": "", "text": _clip(txt, 5000),
                    })
            elif pt in ("custom_tool_call", "function_call"):
                cid = str(pay.get("call_id") or pay.get("id") or "")
                fn = str(pay.get("name") or "exec")
                raw_in = pay.get("input") if pt == "custom_tool_call" else pay.get("arguments")
                inp = _clip(_format_tool_input(raw_in), 4000)
                rec = {
                    "kind": "tool", "category": _classify_tool(fn, inp, ""), "ts": ts, "timestamp": ts_str,
                    "tool": fn, "input": inp, "output": "", "text": "",
                }
                events.append(rec)
                if cid:
                    pending[cid] = rec
            elif pt in ("custom_tool_call_output", "function_call_output"):
                cid = str(pay.get("call_id") or "")
                raw_out = pay.get("output")
                if isinstance(raw_out, list):
                    out_txt = "\n".join(str(x.get("text") if isinstance(x, dict) else x) for x in raw_out)
                else:
                    out_txt = str(raw_out or "")
                out = _clip(out_txt, 6000)
                if cid and cid in pending:
                    rec = pending.pop(cid)
                    rec["output"] = out
                    rec["category"] = _classify_tool(rec["tool"], rec["input"], out)
                elif out:
                    events.append({
                        "kind": "tool", "category": _classify_tool("tool", "", out), "ts": ts, "timestamp": ts_str,
                        "tool": "output", "input": "", "output": out, "text": "",
                    })
    return events


def parse_trajectory(
    path: Path,
    fmt: str = "",
    *,
    budget_hours: float = 8.0,
    graded_ms: Optional[float] = None,
    graded_speedup: Optional[float] = None,
    milestones_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse any supported trajectory file into normalized events, solving curve, and work breakdown."""
    p = path.resolve()
    resolved_fmt = fmt or detect_format(p)
    parsers = {
        "atif-json": _parse_atif,
        "antigravity-jsonl": _parse_antigravity,
        "dsh-jsonl": _parse_dsh,
        "dsh-command-log": _parse_dsh,
        "kimi-wire-jsonl": _parse_kimi,
        "qwen-chat-jsonl": _parse_qwen,
        "claude-session-jsonl": _parse_claude_session,
        "mimo-jsonl": _parse_mimo,
        "codex-rollout-jsonl": _parse_codex_rollout,
    }
    raw_events = parsers.get(resolved_fmt, _parse_dsh)(p)

    # Compute active hours (cap gaps > 10 min as API quota/pause waits so active time matches budget)
    ts_vals = [e["ts"] for e in raw_events if isinstance(e.get("ts"), (int, float))]
    has_real_ts = len(ts_vals) >= max(4, len(raw_events) // 5) and (max(ts_vals) - min(ts_vals) > 30.0)
    if has_real_ts:
        active_s = 0.0
        prev_ts = None
        for e in raw_events:
            t = e.get("ts")
            if isinstance(t, (int, float)):
                if prev_ts is not None:
                    dt = t - prev_ts
                    if 0.0 < dt <= 600.0:
                        active_s += dt
                    elif dt > 600.0:
                        active_s += 5.0
                prev_ts = t
            e["_active_s"] = active_s
        total_s = max(active_s, 1.0)
        scale_h = min(budget_hours, total_s / 3600.0) if total_s > 60 else budget_hours
        if scale_h < budget_hours * 0.25:
            scale_h = budget_hours
        for e in raw_events:
            frac = e["_active_s"] / total_s
            e["progress"] = round(frac, 5)
            e["hours"] = round(frac * scale_h, 3)
    else:
        n_ev = max(len(raw_events) - 1, 1)
        for idx, e in enumerate(raw_events):
            frac = idx / n_ev
            e["progress"] = round(frac, 5)
            e["hours"] = round(frac * budget_hours, 3)

    # Enrich events with index, title, ms_found, and extract candidates + best curve
    candidates: List[Dict[str, Any]] = []
    work_counts = {"read": 0, "edit": 0, "analyze": 0, "verify": 0, "wait": 0}
    kind_counts = {"tool": 0, "thinking": 0, "assistant": 0, "user": 0, "system": 0}
    n_bins = 96
    bin_cats: List[Dict[str, int]] = [{k: 0 for k in work_counts} for _ in range(n_bins)]

    for idx, e in enumerate(raw_events):
        e["index"] = idx
        e.pop("_active_s", None)
        e.pop("ts", None)
        k = e["kind"]
        kind_counts[k] = kind_counts.get(k, 0) + 1
        cat = e["category"]
        if cat in work_counts:
            work_counts[cat] += 1
            b = min(n_bins - 1, max(0, int(e["progress"] * n_bins)))
            bin_cats[b][cat] += 1
        ms_vals = _extract_ms_values(e.get("input", ""), e.get("output", "")) if k == "tool" else []
        e["ms_found"] = ms_vals
        e["title"] = _short_title(k, e.get("tool", ""), e.get("input", ""), e.get("text", ""))
        if ms_vals:
            best_in_step = min(ms_vals)
            candidates.append({
                "t": e["hours"],
                "ms": best_in_step,
                "step": idx,
                "verify": cat == "verify",
                "title": e["title"],
            })

    # Build monotonic best curve + milestones
    best_ms = STARTER_MS
    best_curve: List[Dict[str, Any]] = [{"t": 0.0, "ms": STARTER_MS, "step": 0}]
    milestones: List[Dict[str, Any]] = []

    if milestones_data and milestones_data.get("checkpoints"):
        # Use verified milestone timeline when available (e.g., DeepSeek 1214 Max 24h)
        for sc in milestones_data.get("continuation_self_checks", []):
            candidates.append({
                "t": round(float(sc["hours"]), 3),
                "ms": round(float(sc["ms"][0]), 3),
                "step": int(min(len(raw_events) - 1, max(0, (float(sc["hours"]) / max(budget_hours, 1.0)) * len(raw_events)))),
                "verify": True,
                "title": f"self-check {sc.get('name', '')} ({sc['ms'][0]:.3f} ms)",
            })
        for cp in milestones_data["checkpoints"]:
            h = round(float(cp["hours"]), 3)
            ms = round(float(cp["ms"][0]), 3)
            if ms < best_ms:
                milestones.append({
                    "t": h, "from_ms": round(best_ms, 3), "to_ms": ms,
                    "step": int(min(len(raw_events) - 1, max(0, (h / max(budget_hours, 1.0)) * len(raw_events)))),
                    "title": f"{cp.get('name', 'checkpoint')} ({cp.get('verifier_reward', 0):.3f}×)",
                })
                best_ms = ms
                best_curve.append({"t": h, "ms": ms, "step": milestones[-1]["step"]})
    else:
        floor_ms = (graded_ms - 0.15) if graded_ms else 2.5
        for c in candidates:
            if c["ms"] < floor_ms:
                continue
            if c["ms"] < best_ms - 0.015:
                if best_ms - c["ms"] >= 0.18 or len(milestones) == 0:
                    milestones.append({
                        "t": c["t"],
                        "from_ms": round(best_ms, 3),
                        "to_ms": c["ms"],
                        "step": c["step"],
                        "title": c["title"],
                    })
                best_ms = c["ms"]
                best_curve.append({"t": c["t"], "ms": c["ms"], "step": c["step"]})

    # Keep at most 4 key milestones (largest improvements) ordered by time
    if len(milestones) > 4:
        top4 = sorted(milestones, key=lambda m: -(m["from_ms"] - m["to_ms"]))[:4]
        milestones = sorted(top4, key=lambda m: m["t"])

    end_t = max([budget_hours] + [pt["t"] for pt in best_curve])
    final_ms = round(graded_ms, 3) if graded_ms else round(best_ms, 3)
    if best_curve[-1]["t"] < end_t:
        best_curve.append({"t": round(end_t, 3), "ms": final_ms, "step": max(len(raw_events) - 1, 0)})

    # Work breakdown percentages & dominant lane per bin
    total_work = max(sum(work_counts.values()), 1)
    work_pct = {k: round(v / total_work * 100.0, 1) for k, v in work_counts.items()}
    lanes = {k: [] for k in work_counts}
    for b_idx, counts in enumerate(bin_cats):
        for k in work_counts:
            lanes[k].append(1 if counts[k] > 0 else 0)

    return {
        "format": resolved_fmt,
        "event_count": len(raw_events),
        "kind_counts": kind_counts,
        "work_counts": work_counts,
        "work_pct": work_pct,
        "lanes": lanes,
        "budget_hours": round(end_t, 2),
        "starter_ms": STARTER_MS,
        "final_ms": final_ms,
        "graded_ms": round(graded_ms, 3) if graded_ms else None,
        "graded_speedup": round(graded_speedup, 3) if graded_speedup else None,
        "best_curve": best_curve,
        "candidates": candidates[:260],
        "milestones": milestones,
        "events": raw_events,
    }
