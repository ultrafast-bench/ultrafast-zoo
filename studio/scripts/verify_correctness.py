#!/usr/bin/env python3
"""Reproducible functional correctness verification suite for Ultrafast-Zoo runtimes.

Evaluates one or more artifacts (via hot-swap or standalone OpenAI-compatible server)
against a reference baseline (`starter` by default) across four complementary pillars:
  1. downstream : GSM8K, HumanEval (Pass@1 with subprocess execution), MATH-500 (thinking)
  2. longctx    : 8K / 32K / 64K / 96K / 120K single-needle and multi-needle NIAH
  3. thinking   : Thinking-mode structure, reasoning_effort controls, multi-turn & bilingual logic
  4. tools      : Single-tool, parallel-tool, negative abstention, multi-turn & thinking tool calling
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_SUITES = ("downstream", "longctx", "thinking", "tools")

HAYSTACK_PARAGRAPHS = [
    "In coastal observatories, automated tide gauges sample sea-level fluctuations every six minutes and transmit compressed telemetry packets to archival stations inland. Engineers calibrate pressure transducers twice a year to account for seasonal salinity drift and biofouling along harbor pilings.",
    "Modern alpine railways rely on regenerative braking inverters that return kinetic energy from descending trains back into the overhead catenary grid. Dispatchers coordinate uphill and downhill departures so that peak traction demand coincides with maximum braking supply.",
    "Botanical seed banks maintain sub-zero vaults where accessions are dried to low equilibrium moisture content before foil sealing. Periodic germination audits verify viability across decades without depleting rare landrace collections.",
    "Acoustic monitoring buoys deployed across shipping lanes separate low-frequency propeller cavitation from biological vocalizations using adaptive spectral filters. Analysts aggregate hourly noise budgets to guide voluntary vessel speed reductions.",
    "Municipal water networks combine district metering areas with transient pressure loggers to isolate hairline leaks beneath arterial roads. Nighttime minimum flow baselines reveal gradual losses long before surface pooling appears.",
    "Precision horology workshops balance escapement springs under controlled humidity because microscopic oxidation alters elasticity over time. Apprentices measure beat error across six orientations before regulating daily rate.",
    "Glaciologists drill shallow firn cores across high-altitude plateaus to reconstruct regional aerosol deposition over recent centuries. Continuous flow analysis melts samples cleanly to separate dust horizons from volcanic sulfate spikes.",
    "Regional power grids schedule synchronous condensers alongside inverter-based renewables to preserve rotational inertia during sudden frequency excursions. Fast protection relays monitor phase-angle separation across interties every millisecond.",
    "Historical cartographers compare copperplate engravings against modern lidar elevation models to trace abandoned river meanders and silted ports. Marginal scale bars often reveal localized survey units that differed between neighboring provinces.",
    "Subterranean fiber trunks routed through railway tunnels employ distributed acoustic sensing to detect ground vibration from nearby excavation. Optical time-domain reflectometers localize attenuation anomalies within a few meters.",
    "Commercial greenhouses regulate vapor-pressure deficit using retractable shade curtains, roof vents, and fogging nozzles tied to leaf-temperature sensors. Balanced transpiration keeps calcium transport steady in fast-growing fruit crops.",
    "Deep-sea hydrothermal surveys map chimney mineral composition with Raman spectrometers mounted on remotely operated vehicles. Steep thermal gradients sustain chemosynthetic mats within centimeters of near-freezing bottom water.",
]


def http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:400]}") from exc


def get_active_model(base_url: str) -> str:
    models = http_json(f"{base_url.rstrip('/')}/v1/models", timeout_s=30.0)
    return models["data"][0]["id"]


def hotswap_artifact(base_url: str, artifact: str, timeout_s: float = 900.0) -> Tuple[str, float]:
    t0 = time.monotonic()
    resp = http_json(
        f"{base_url.rstrip('/')}/v1/runtime/switch",
        {"artifact": artifact},
        timeout_s=timeout_s,
    )
    dt = time.monotonic() - t0
    return resp["active"]["model_id"], dt


def chat_complete(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    max_tokens: int = 1024,
    thinking_mode: str = "chat",
    reasoning_effort: Any = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
        "thinking_mode": thinking_mode,
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if tools is not None:
        body["tools"] = tools
    t0 = time.monotonic()
    resp = http_json(f"{base_url.rstrip('/')}/v1/chat/completions", body, timeout_s=timeout_s)
    resp["_client_elapsed_s"] = round(time.monotonic() - t0, 4)
    return resp


def fetch_hf_rows(dataset: str, config: str, split: str, limit: int, cache_path: Path) -> List[Dict[str, Any]]:
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) >= limit:
            return cached[:limit]
    rows: List[Dict[str, Any]] = []
    offset = 0
    while len(rows) < limit:
        batch = min(100, limit - len(rows))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={urllib.request.quote(dataset, safe='/')}"
            f"&config={urllib.request.quote(config, safe='')}"
            f"&split={urllib.request.quote(split, safe='')}"
            f"&offset={offset}&length={batch}"
        )
        data = http_json(url, timeout_s=60.0)
        got = [item["row"] for item in data.get("rows", [])]
        if not got:
            break
        rows.extend(got)
        offset += len(got)
        if len(got) < batch:
            break
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows[:limit]


def load_datasets(
    cache_dir: Path,
    gsm8k_n: int,
    humaneval_n: int,
    math500_n: int,
) -> Dict[str, List[Dict[str, Any]]]:
    gsm8k = fetch_hf_rows("openai/gsm8k", "main", "test", gsm8k_n, cache_dir / "gsm8k_test.json") if gsm8k_n > 0 else []
    humaneval = (
        fetch_hf_rows("openai/openai_humaneval", "openai_humaneval", "test", humaneval_n, cache_dir / "humaneval_test.json")
        if humaneval_n > 0
        else []
    )
    math500_all = (
        fetch_hf_rows("HuggingFaceH4/MATH-500", "default", "test", 500, cache_dir / "math500_test.json")
        if math500_n > 0
        else []
    )
    math500: List[Dict[str, Any]] = []
    if math500_n > 0:
        by_level: Dict[int, List[Dict[str, Any]]] = {lvl: [] for lvl in range(1, 6)}
        for row in math500_all:
            lvl = int(row.get("level", 1))
            by_level.setdefault(lvl, []).append(row)
        per_lvl = max(1, math500_n // 5)
        for lvl in range(1, 6):
            math500.extend(by_level.get(lvl, [])[:per_lvl])
        if len(math500) < math500_n:
            seen = {r["unique_id"] for r in math500}
            for row in math500_all:
                if row["unique_id"] not in seen:
                    math500.append(row)
                    seen.add(row["unique_id"])
                if len(math500) >= math500_n:
                    break
        math500 = math500[:math500_n]
    return {"gsm8k": gsm8k, "humaneval": humaneval, "math500": math500}


def _norm_number(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    s = raw.strip().replace(",", "").replace("$", "").replace("%", "")
    s = re.sub(r"^\$+|\$+$", "", s).strip().rstrip(".")
    if not s:
        return None
    try:
        val = float(s)
        if math.isfinite(val):
            if abs(val - round(val)) < 1e-9:
                return str(int(round(val)))
            return f"{val:.6g}"
    except ValueError:
        pass
    return s


def extract_gsm8k_answer(text: str) -> Optional[str]:
    m = re.search(r"####\s*([-+]?\$?[\d,]+(?:\.\d+)?)", text)
    if m:
        return _norm_number(m.group(1))
    boxed = extract_last_boxed(text)
    if boxed:
        nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", boxed)
        if nums:
            return _norm_number(nums[-1])
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
    return _norm_number(nums[-1]) if nums else None


def extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_math_expr(expr: Optional[str]) -> str:
    if not expr:
        return ""
    s = expr.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("$", "").replace(" ", "")
    # Strip trailing unit wrappers only when preceded by a numeric/symbolic value (not standalone \text{Evelyn})
    s = re.sub(r"(?<=[\d}\)])(?:\\text|\\mathrm)\{[A-Za-z%°/\-\.]+\}$", "", s)
    s = re.sub(r"\^\{\\circ\}$|\^\\circ$|°$", "", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    # Strip leading variable assignment / set wrapper (e.g., "x=3,5,7", "x\\in\\{3,5,7\\}")
    m_in = re.fullmatch(r"[A-Za-z]\\in\\?\{(.+?)\\?\}", s)
    if m_in:
        s = m_in.group(1)
    else:
        s = re.sub(r"^[A-Za-z]=", "", s)
    # Canonicalize single-token \sqrt2 -> \sqrt{2}
    s = re.sub(r"\\sqrt([0-9A-Za-z])", r"\\sqrt{\1}", s)
    s = s.rstrip(".")
    # Canonical simple \frac{a}{b} -> float if exact integer/decimal match possible
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m and int(m.group(3)) != 0:
        sign = -1 if m.group(1) == "-" else 1
        num = sign * int(m.group(2))
        den = int(m.group(3))
        g = math.gcd(abs(num), abs(den))
        num, den = num // g, den // g
        if den < 0:
            num, den = -num, -den
        return str(num) if den == 1 else f"\\frac{{{num}}}{{{den}}}"
    num_norm = _norm_number(s)
    if num_norm is not None and re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?)", s):
        return num_norm
    return s


def math_answers_equal(pred: Optional[str], gold: str) -> bool:
    np = normalize_math_expr(pred)
    ng = normalize_math_expr(gold)
    if not np or not ng:
        return False
    if np == ng:
        return True
    # Compare unordered comma-separated solution lists (not ordered tuples/intervals)
    if "," in np and "," in ng and not any(ch in np + ng for ch in "()[]"):
        ps = sorted(normalize_math_expr(x) for x in np.split(",") if x)
        gs = sorted(normalize_math_expr(x) for x in ng.split(",") if x)
        if ps == gs:
            return True
    try:
        def _to_float(v: str) -> float:
            m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", v)
            if m:
                return int(m.group(1)) / int(m.group(2))
            return float(v)
        return abs(_to_float(np) - _to_float(ng)) < 1e-6
    except ValueError:
        return False


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = blocks[0] if blocks else text
    if f"def {entry_point}" in candidate:
        # Preserve all imports and helper definitions preceding `def {entry_point}` in the prompt
        # (e.g., `encode_cyclic` in HumanEval/38 and `encode_shift` in HumanEval/50).
        m = re.search(rf"^def\s+{re.escape(entry_point)}\b", prompt, flags=re.MULTILINE)
        prompt_prefix = prompt[: m.start()].rstrip() if m else ""
        if prompt_prefix:
            # Avoid duplicating helper defs if the model already copied them verbatim
            kept = []
            for chunk in re.split(r"(?m)^(?=def\s+|class\s+|from\s+|import\s+)", prompt_prefix):
                chunk_s = chunk.strip()
                if not chunk_s:
                    continue
                m_def = re.match(r"^(?:def|class)\s+([A-Za-z_]\w*)\b", chunk_s)
                if m_def and re.search(rf"^(?:def|class)\s+{re.escape(m_def.group(1))}\b", candidate, flags=re.MULTILINE):
                    continue
                kept.append(chunk_s)
            prefix = "\n\n".join(kept) + "\n\n" if kept else ""
            return prefix + candidate
        return candidate
    # Model completed the function body only
    lines = candidate.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        candidate = "\n".join(("    " + l if l.strip() else l) for l in lines)
    return prompt + "\n" + candidate


def run_humaneval_test(code: str, test_src: str, entry_point: str, timeout_s: float = 5.0) -> Tuple[bool, str]:
    script = f"{code}\n\n{test_src}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:180] if err else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        Path(path).unlink(missing_ok=True)


def run_gsm8k(base_url: str, model: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    correct = 0
    for idx, row in enumerate(rows):
        gold = extract_gsm8k_answer(row["answer"])
        msgs = [
            {
                "role": "system",
                "content": "Solve the grade-school math problem step by step. Put the final numeric answer on the last line formatted exactly as: #### <number>",
            },
            {"role": "user", "content": row["question"]},
        ]
        resp = chat_complete(base_url, model, msgs, max_tokens=1024, thinking_mode="chat")
        content = resp["choices"][0]["message"]["content"]
        pred = extract_gsm8k_answer(content)
        ok = pred is not None and pred == gold
        correct += int(ok)
        items.append({
            "id": f"gsm8k_{idx}",
            "gold": gold,
            "pred": pred,
            "correct": ok,
            "finish_reason": resp["choices"][0]["finish_reason"],
            "completion_tokens": resp["usage"]["completion_tokens"],
            "decode_tps": resp.get("metrics", {}).get("decode_tps"),
            "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        })
    n = len(items)
    return {
        "benchmark": "gsm8k",
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "items": items,
    }


def run_humaneval(base_url: str, model: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    passed = 0
    for row in rows:
        msgs = [
            {
                "role": "system",
                "content": "You are an expert Python programmer. Complete the requested Python function accurately and concisely inside a single ```python code block including the function signature.",
            },
            {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{row['prompt']}\n```"},
        ]
        resp = chat_complete(base_url, model, msgs, max_tokens=1024, thinking_mode="chat")
        content = resp["choices"][0]["message"]["content"]
        code = extract_python_code(content, row["prompt"], row["entry_point"])
        ok, status = run_humaneval_test(code, row["test"], row["entry_point"])
        passed += int(ok)
        items.append({
            "id": row["task_id"],
            "entry_point": row["entry_point"],
            "passed": ok,
            "status": status,
            "finish_reason": resp["choices"][0]["finish_reason"],
            "completion_tokens": resp["usage"]["completion_tokens"],
            "decode_tps": resp.get("metrics", {}).get("decode_tps"),
            "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        })
    n = len(items)
    return {
        "benchmark": "humaneval",
        "n": n,
        "passed": passed,
        "pass_at_1": round(passed / n, 4) if n else 0.0,
        "items": items,
    }


def run_math500_thinking(base_url: str, model: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    correct = 0
    format_valid = 0
    for row in rows:
        msgs = [
            {
                "role": "system",
                "content": "Solve the competition math problem carefully and put your final simplified answer inside \\boxed{...}.",
            },
            {"role": "user", "content": row["problem"]},
        ]
        resp = chat_complete(
            base_url,
            model,
            msgs,
            max_tokens=4096,
            thinking_mode="thinking",
            reasoning_effort="low",
        )
        msg = resp["choices"][0]["message"]
        content = msg.get("content", "")
        reasoning = msg.get("reasoning_content", "")
        pred = extract_last_boxed(content)
        if pred is None:
            pred = extract_last_boxed(reasoning)
        ok = math_answers_equal(pred, row["answer"])
        valid = bool(resp.get("metrics", {}).get("encoding_parse_valid", False)) and resp["choices"][0]["finish_reason"] == "stop"
        correct += int(ok)
        format_valid += int(valid)
        items.append({
            "id": row["unique_id"],
            "level": row["level"],
            "subject": row["subject"],
            "gold": row["answer"],
            "pred": pred,
            "correct": ok,
            "format_valid": valid,
            "finish_reason": resp["choices"][0]["finish_reason"],
            "reasoning_tokens": resp["usage"].get("completion_tokens_details", {}).get("reasoning_tokens", 0),
            "completion_tokens": resp["usage"]["completion_tokens"],
            "decode_tps": resp.get("metrics", {}).get("decode_tps"),
            "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        })
    n = len(items)
    return {
        "benchmark": "math500_thinking",
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "format_valid": format_valid,
        "format_valid_rate": round(format_valid / n, 4) if n else 0.0,
        "items": items,
    }


def _load_tokenizer(tokenizer_path: Optional[Path]):
    if tokenizer_path and tokenizer_path.is_file():
        try:
            from tokenizers import Tokenizer
            return Tokenizer.from_file(str(tokenizer_path))
        except Exception:
            return None
    return None


def build_niah_prompt(
    target_tokens: int,
    needles: List[Tuple[float, str, str]],
    tokenizer: Any = None,
) -> str:
    """Build a natural-prose haystack calibrated to `target_tokens` with needles at given depths."""
    sample_block = "\n\n".join(HAYSTACK_PARAGRAPHS)
    if tokenizer is not None:
        toks_per_block = len(tokenizer.encode(sample_block, add_special_tokens=False).ids)
    else:
        toks_per_block = max(1, len(sample_block) // 4)
    overhead = 180
    usable = max(512, target_tokens - overhead)
    n_paras = max(len(HAYSTACK_PARAGRAPHS), int(round(usable / (toks_per_block / len(HAYSTACK_PARAGRAPHS)))))
    paras = [f"[Archive Entry {i + 1:04d}] {HAYSTACK_PARAGRAPHS[i % len(HAYSTACK_PARAGRAPHS)]}" for i in range(n_paras)]

    # Insert needles in reverse depth order so indices stay accurate
    for depth, label, secret in sorted(needles, key=lambda x: x[0], reverse=True):
        pos = max(0, min(len(paras), int(round(depth * len(paras)))))
        paras.insert(
            pos,
            f"[Verification Note] The unique archival passkey for {label} is {secret}. Keep this exact code unchanged.",
        )

    doc = "\n\n".join(paras)
    if tokenizer is not None:
        # Fine-trim if slightly over target_tokens so prompt_tokens + budget <= 131072
        ids = tokenizer.encode(doc, add_special_tokens=False).ids
        if len(ids) > target_tokens - 120:
            ratio = (target_tokens - 150) / len(ids)
            keep_paras = max(4, int(len(paras) * ratio))
            # Rebuild cleanly at exact paragraph count
            paras = [f"[Archive Entry {i + 1:04d}] {HAYSTACK_PARAGRAPHS[i % len(HAYSTACK_PARAGRAPHS)]}" for i in range(keep_paras)]
            for depth, label, secret in sorted(needles, key=lambda x: x[0], reverse=True):
                pos = max(0, min(len(paras), int(round(depth * len(paras)))))
                paras.insert(
                    pos,
                    f"[Verification Note] The unique archival passkey for {label} is {secret}. Keep this exact code unchanged.",
                )
            doc = "\n\n".join(paras)

    if len(needles) == 1:
        label = needles[0][1]
        question = f"What is the exact archival passkey for {label} mentioned in the document above? Reply with ONLY the passkey string."
    else:
        labels = ", ".join(n[1] for n in needles)
        question = (
            f"List the exact archival passkeys for {labels} mentioned in the document above, "
            "one per line in the format `<label>: <passkey>`."
        )
    return f"{doc}\n\nQuestion: {question}"


def run_longctx_suite(base_url: str, model: str, tokenizer_path: Optional[Path]) -> Dict[str, Any]:
    tok = _load_tokenizer(tokenizer_path)
    cases: List[Dict[str, Any]] = []
    lengths = [8192, 32768, 65536, 98304, 120000]
    depths = [0.10, 0.50, 0.90]
    for tgt in lengths:
        for d in depths:
            secret = f"KEY-{tgt // 1000}K-{int(d * 100):02d}-{hashlib.md5(f'{tgt}:{d}'.encode()).hexdigest()[:6].upper()}"
            cases.append({
                "id": f"niah_{tgt // 1000}k_d{int(d * 100):02d}",
                "kind": "single_needle",
                "target_tokens": tgt,
                "depths": [d],
                "needles": [(d, "Station-Alpha", secret)],
            })
    for tgt in (65536, 120000):
        needles = [
            (0.15, "Beacon-North", f"NORTH-{tgt // 1000}K-7319"),
            (0.50, "Beacon-Central", f"CENTR-{tgt // 1000}K-4826"),
            (0.85, "Beacon-South", f"SOUTH-{tgt // 1000}K-9154"),
        ]
        cases.append({
            "id": f"multi_needle_{tgt // 1000}k",
            "kind": "multi_needle",
            "target_tokens": tgt,
            "depths": [0.15, 0.50, 0.85],
            "needles": needles,
        })

    items = []
    passed = 0
    for case in cases:
        prompt = build_niah_prompt(case["target_tokens"], case["needles"], tok)
        msgs = [
            {"role": "system", "content": "You are a precise document retrieval assistant."},
            {"role": "user", "content": prompt},
        ]
        resp = chat_complete(base_url, model, msgs, max_tokens=128, thinking_mode="chat", timeout_s=600.0)
        content = resp["choices"][0]["message"]["content"].strip()
        expected = [sec for _, _, sec in case["needles"]]
        found = [sec for sec in expected if sec in content]
        ok = len(found) == len(expected)
        passed += int(ok)
        items.append({
            "id": case["id"],
            "kind": case["kind"],
            "target_tokens": case["target_tokens"],
            "prompt_tokens": resp["usage"]["prompt_tokens"],
            "depths": case["depths"],
            "expected": expected,
            "found": found,
            "passed": ok,
            "prefill_ms": round(resp.get("metrics", {}).get("prefill_seconds", 0.0) * 1000.0, 2),
            "decode_tps": resp.get("metrics", {}).get("decode_tps"),
            "output": content[:200],
            "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        })
    n = len(items)
    return {
        "suite": "longctx",
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "items": items,
    }


def run_thinking_suite(base_url: str, model: str) -> Dict[str, Any]:
    cases = [
        {
            "id": "think_arith_low",
            "effort": "low",
            "messages": [{"role": "user", "content": "Compute (37 * 43) - (19 * 29). Give the exact integer."}],
            "check": lambda c: "1040" in c.replace(",", ""),
            "expected": "1040",
        },
        {
            "id": "think_arith_high",
            "effort": "high",
            "messages": [{"role": "user", "content": "What is the remainder when 7^2025 is divided by 10? Give the single digit."}],
            "check": lambda c: bool(re.search(r"\b7\b", c)),
            "expected": "7",
        },
        {
            "id": "think_effort_int25",
            "effort": 25,
            "messages": [{"role": "user", "content": "A train travels 180 km at 60 km/h and returns the same 180 km at 90 km/h. What is the average speed for the round trip in km/h?"}],
            "check": lambda c: bool(re.search(r"\b72\b", c)),
            "expected": "72",
        },
        {
            "id": "think_zh_logic",
            "effort": "low",
            "messages": [{"role": "user", "content": "甲、乙、丙三人中只有一人说了真话。甲说：乙在说谎；乙说：丙在说谎；丙说：甲和乙都在说谎。请问谁说了真话？请明确给出答案。"}],
            "check": lambda c: "乙" in c and not c.strip().startswith("甲"),
            "expected": "乙",
        },
        {
            "id": "think_combinatorics",
            "effort": "low",
            "messages": [{"role": "user", "content": "How many ways can you choose 3 committee members from 10 people? Reply with the exact integer."}],
            "check": lambda c: "120" in c,
            "expected": "120",
        },
        {
            "id": "think_code_trace",
            "effort": "low",
            "messages": [{"role": "user", "content": "What does this Python snippet print?\n```python\nx = [1, 2, 3, 4]\nprint(sum(v * v for v in x if v % 2 == 1))\n```"}],
            "check": lambda c: bool(re.search(r"\b10\b", c)),
            "expected": "10",
        },
        {
            "id": "think_multiturn",
            "effort": "low",
            "messages": [
                {"role": "user", "content": "Let a = 14 and b = 9. What is a * b?"},
                {"role": "assistant", "content": "14 * 9 = 126."},
                {"role": "user", "content": "Now subtract 37 from that result and divide by 1. Wait, divide by 1 gives what? Actually divide (result - 37) by 89. Give the exact number."},
            ],
            "check": lambda c: bool(re.search(r"\b1\b", c)),
            "expected": "1",
        },
        {
            "id": "think_prime_factor",
            "effort": "low",
            "messages": [{"role": "user", "content": "What is the largest prime factor of 2023? Give the exact integer."}],
            "check": lambda c: "17" in c,
            "expected": "17",
        },
    ]

    items = []
    passed = 0
    format_ok = 0
    for case in cases:
        resp = chat_complete(
            base_url,
            model,
            case["messages"],
            max_tokens=2048,
            thinking_mode="thinking",
            reasoning_effort=case["effort"],
        )
        msg = resp["choices"][0]["message"]
        content = msg.get("content", "")
        reasoning = msg.get("reasoning_content", "")
        r_tokens = resp["usage"].get("completion_tokens_details", {}).get("reasoning_tokens", 0)
        f_valid = bool(resp.get("metrics", {}).get("encoding_parse_valid", False)) and resp["choices"][0]["finish_reason"] == "stop" and r_tokens > 0 and bool(reasoning.strip())
        ans_ok = bool(case["check"](content))
        ok = f_valid and ans_ok
        passed += int(ok)
        format_ok += int(f_valid)
        items.append({
            "id": case["id"],
            "effort": case["effort"],
            "expected": case["expected"],
            "answer_ok": ans_ok,
            "format_valid": f_valid,
            "passed": ok,
            "reasoning_tokens": r_tokens,
            "completion_tokens": resp["usage"]["completion_tokens"],
            "finish_reason": resp["choices"][0]["finish_reason"],
            "output": content[:220],
            "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        })
    n = len(items)
    return {
        "suite": "thinking",
        "n": n,
        "passed": passed,
        "format_valid": format_ok,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "items": items,
    }


def _parse_tc_args(tc: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
    fn = tc.get("function", {})
    name = fn.get("name", "")
    raw = fn.get("arguments", "{}")
    if isinstance(raw, dict):
        return name, raw
    try:
        parsed = json.loads(raw)
        return name, parsed if isinstance(parsed, dict) else None
    except Exception:
        return name, None


def run_tools_suite(base_url: str, model: str) -> Dict[str, Any]:
    common_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_mortgage",
                "description": "Compute monthly mortgage payment.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number"},
                        "annual_rate_pct": {"type": "number"},
                        "years": {"type": "integer"},
                    },
                    "required": ["principal", "annual_rate_pct", "years"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_flights",
                "description": "Search available direct flights between two IATA airport codes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {"type": "string"},
                        "destination": {"type": "string"},
                        "date": {"type": "string", "description": "YYYY-MM-DD"},
                        "passengers": {"type": "integer"},
                    },
                    "required": ["origin", "destination", "date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_inventory",
                "description": "Look up warehouse stock level for a product SKU.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "warehouse": {"type": "string"},
                    },
                    "required": ["sku"],
                },
            },
        },
    ]

    items = []
    passed = 0

    # 1-4: Single-tool selection & typed JSON arguments
    single_cases = [
        (
            "tool_single_weather",
            "Check the current weather in Tokyo in celsius.",
            "get_weather",
            lambda a: "tokyo" in str(a.get("city", "")).lower() and a.get("unit") == "celsius",
        ),
        (
            "tool_single_mortgage",
            "Use the mortgage calculator for a $450,000 principal at 6.25% annual rate over 30 years.",
            "calculate_mortgage",
            lambda a: abs(float(a.get("principal", 0)) - 450000) < 1e-3
            and abs(float(a.get("annual_rate_pct", 0)) - 6.25) < 1e-3
            and int(a.get("years", 0)) == 30,
        ),
        (
            "tool_single_flight",
            "Find flights from SFO to NRT on 2027-03-15 for 2 passengers.",
            "search_flights",
            lambda a: str(a.get("origin", "")).upper() == "SFO"
            and str(a.get("destination", "")).upper() == "NRT"
            and str(a.get("date", "")) == "2027-03-15"
            and int(a.get("passengers", 0)) == 2,
        ),
        (
            "tool_single_inventory",
            "Check stock for SKU-88412 in warehouse WEST-2.",
            "query_inventory",
            lambda a: "88412" in str(a.get("sku", "")) and "west-2" in str(a.get("warehouse", "")).lower(),
        ),
    ]
    for cid, prompt, exp_name, arg_fn in single_cases:
        msgs = [
            {"role": "system", "content": "You are a helpful assistant. Call tools whenever needed to answer accurately."},
            {"role": "user", "content": prompt},
        ]
        resp = chat_complete(base_url, model, msgs, max_tokens=512, thinking_mode="chat", tools=common_tools)
        tcs = resp["choices"][0]["message"].get("tool_calls") or []
        valid_json = False
        ok = False
        parsed_calls = []
        for tc in tcs:
            name, args = _parse_tc_args(tc)
            parsed_calls.append({"name": name, "args": args})
            if args is not None:
                valid_json = True
                if name == exp_name and arg_fn(args):
                    ok = True
        ok = ok and resp["choices"][0]["finish_reason"] == "tool_calls" and len(tcs) == 1
        passed += int(ok)
        items.append({
            "id": cid,
            "kind": "single_tool",
            "passed": ok,
            "valid_json": valid_json,
            "finish_reason": resp["choices"][0]["finish_reason"],
            "calls": parsed_calls,
        })

    # 5-6: Parallel / multi-tool calling
    parallel_cases = [
        (
            "tool_parallel_weather_2cities",
            "Get the current weather in both Paris and Seoul in celsius using tool calls.",
            lambda calls: len(calls) >= 2
            and all(c["name"] == "get_weather" and c["args"] is not None for c in calls)
            and any("paris" in str(c["args"].get("city", "")).lower() for c in calls)
            and any("seoul" in str(c["args"].get("city", "")).lower() for c in calls),
        ),
        (
            "tool_parallel_mixed",
            "Please simultaneously check inventory for SKU-1009 and check the weather in Zurich in celsius.",
            lambda calls: len(calls) >= 2
            and any(c["name"] == "query_inventory" and c["args"] and "1009" in str(c["args"].get("sku", "")) for c in calls)
            and any(c["name"] == "get_weather" and c["args"] and "zurich" in str(c["args"].get("city", "")).lower() for c in calls),
        ),
    ]
    for cid, prompt, check_fn in parallel_cases:
        msgs = [
            {"role": "system", "content": "You are a helpful assistant. You may issue multiple tool calls in parallel when needed."},
            {"role": "user", "content": prompt},
        ]
        resp = chat_complete(base_url, model, msgs, max_tokens=512, thinking_mode="chat", tools=common_tools)
        tcs = resp["choices"][0]["message"].get("tool_calls") or []
        parsed_calls = [{"name": n, "args": a} for n, a in (_parse_tc_args(tc) for tc in tcs)]
        ok = resp["choices"][0]["finish_reason"] == "tool_calls" and bool(check_fn(parsed_calls))
        passed += int(ok)
        items.append({
            "id": cid,
            "kind": "parallel_tool",
            "passed": ok,
            "finish_reason": resp["choices"][0]["finish_reason"],
            "calls": parsed_calls,
        })

    # 7-8: Negative abstention (no tool should be called)
    abstain_cases = [
        ("tool_abstain_general", "What is the capital of France? Answer directly in one sentence.", lambda c: "paris" in c.lower()),
        ("tool_abstain_math", "What is 15 + 27? Answer directly.", lambda c: "42" in c),
    ]
    for cid, prompt, text_fn in abstain_cases:
        msgs = [
            {"role": "system", "content": "You are a helpful assistant. Only call a tool when external live data or a specialized tool is genuinely required."},
            {"role": "user", "content": prompt},
        ]
        resp = chat_complete(base_url, model, msgs, max_tokens=256, thinking_mode="chat", tools=common_tools)
        msg = resp["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        ok = resp["choices"][0]["finish_reason"] == "stop" and len(tcs) == 0 and bool(text_fn(msg.get("content", "")))
        passed += int(ok)
        items.append({
            "id": cid,
            "kind": "abstention",
            "passed": ok,
            "finish_reason": resp["choices"][0]["finish_reason"],
            "calls": tcs,
            "output": msg.get("content", "")[:160],
        })

    # 9-10: Multi-turn tool call -> tool result -> final synthesis (chat + thinking!)
    for cid, mode in [("tool_multiturn_chat", "chat"), ("tool_multiturn_thinking", "thinking")]:
        msgs = [
            {"role": "system", "content": "You are a helpful assistant. Use tools to check live stock before answering."},
            {"role": "user", "content": "How many units of SKU-55201 are available in warehouse EAST-1, and is that enough for an order of 120 units?"},
        ]
        r1 = chat_complete(
            base_url,
            model,
            msgs,
            max_tokens=1024,
            thinking_mode=mode,
            reasoning_effort="low" if mode == "thinking" else None,
            tools=common_tools,
        )
        m1 = r1["choices"][0]["message"]
        tcs1 = m1.get("tool_calls") or []
        turn1_ok = False
        parsed1 = []
        for tc in tcs1:
            n, a = _parse_tc_args(tc)
            parsed1.append({"name": n, "args": a})
            if n == "query_inventory" and a and "55201" in str(a.get("sku", "")):
                turn1_ok = True
        turn2_ok = False
        final_out = ""
        if turn1_ok:
            tc_id = tcs1[0].get("id", "call_1")
            msgs2 = msgs + [
                {"role": "assistant", "content": m1.get("content", ""), "tool_calls": tcs1},
                {"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"sku": "SKU-55201", "warehouse": "EAST-1", "available_units": 145})},
            ]
            r2 = chat_complete(
                base_url,
                model,
                msgs2,
                max_tokens=1024,
                thinking_mode=mode,
                reasoning_effort="low" if mode == "thinking" else None,
                tools=common_tools,
            )
            m2 = r2["choices"][0]["message"]
            final_out = m2.get("content", "")
            tcs2 = m2.get("tool_calls") or []
            turn2_ok = (
                r2["choices"][0]["finish_reason"] == "stop"
                and len(tcs2) == 0
                and "145" in final_out
                and any(w in final_out.lower() for w in ("yes", "enough", "sufficient", "surplus", "25"))
            )
        ok = turn1_ok and turn2_ok
        passed += int(ok)
        items.append({
            "id": cid,
            "kind": f"multiturn_{mode}",
            "turn1_ok": turn1_ok,
            "turn2_ok": turn2_ok,
            "passed": ok,
            "turn1_calls": parsed1,
            "final_output": final_out[:220],
        })

    n = len(items)
    return {
        "suite": "tools",
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "items": items,
    }


def compute_parity(ref: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    parity: Dict[str, Any] = {}
    if "downstream" in ref and "downstream" in cand:
        for bname, key_ans, key_ok in [
            ("gsm8k", "pred", "correct"),
            ("humaneval", "passed", "passed"),
            ("math500_thinking", "pred", "correct"),
        ]:
            if bname in ref["downstream"] and bname in cand["downstream"]:
                rmap = {it["id"]: it for it in ref["downstream"][bname]["items"]}
                cmap = {it["id"]: it for it in cand["downstream"][bname]["items"]}
                shared = [k for k in rmap if k in cmap]
                n = len(shared)
                if n:
                    ok_agree = sum(1 for k in shared if rmap[k][key_ok] == cmap[k][key_ok])
                    ans_agree = sum(1 for k in shared if rmap[k][key_ans] == cmap[k][key_ans])
                    hash_agree = sum(1 for k in shared if rmap[k].get("content_hash") == cmap[k].get("content_hash"))
                    parity[bname] = {
                        "n": n,
                        "outcome_parity": round(ok_agree / n, 4),
                        "answer_parity": round(ans_agree / n, 4),
                        "exact_text_parity": round(hash_agree / n, 4),
                    }
    for sname in ("longctx", "thinking", "tools"):
        if sname in ref and sname in cand:
            rmap = {it["id"]: it for it in ref[sname]["items"]}
            cmap = {it["id"]: it for it in cand[sname]["items"]}
            shared = [k for k in rmap if k in cmap]
            n = len(shared)
            if n:
                ok_agree = sum(1 for k in shared if rmap[k]["passed"] == cmap[k]["passed"])
                parity[sname] = {
                    "n": n,
                    "outcome_parity": round(ok_agree / n, 4),
                }
    return parity


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Ultrafast-Zoo Functional Correctness & Downstream Benchmark Report",
        "",
        f"- Reference baseline: `{report['reference']}`",
        f"- Suites: {', '.join(report['suites'])}",
        "",
        "## Summary Table",
        "",
        "| Runtime | GSM8K Acc | HumanEval Pass@1 | MATH-500 (Thinking) | 128K Long-Ctx NIAH | Thinking Suite | Tool Calling |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    def _fmt(obj: Optional[Dict[str, Any]], num_k: str, rate_k: str) -> str:
        if not obj:
            return "—"
        return f"{obj[num_k]}/{obj['n']} ({obj[rate_k] * 100:.1f}%)"

    for slug, res in report["results"].items():
        ds = res.get("downstream", {})
        g = ds.get("gsm8k")
        h = ds.get("humaneval")
        m = ds.get("math500_thinking")
        lc = res.get("longctx")
        th = res.get("thinking")
        tl = res.get("tools")
        lines.append(
            f"| `{slug}` | "
            f"{_fmt(g, 'correct', 'accuracy')} | "
            f"{_fmt(h, 'passed', 'pass_at_1')} | "
            f"{_fmt(m, 'correct', 'accuracy')} | "
            f"{_fmt(lc, 'passed', 'pass_rate')} | "
            f"{_fmt(th, 'passed', 'pass_rate')} | "
            f"{_fmt(tl, 'passed', 'pass_rate')} |"
        )
    if report.get("parity_vs_reference"):
        lines.extend([
            "",
            f"## Per-Item Parity vs `{report['reference']}`",
            "",
            "| Candidate | Suite / Benchmark | Items | Outcome Parity | Answer Parity | Exact Text Match |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for slug, pmap in report["parity_vs_reference"].items():
            for name, p in pmap.items():
                ans = f"{p['answer_parity']*100:.1f}%" if "answer_parity" in p else "—"
                txt = f"{p['exact_text_parity']*100:.1f}%" if "exact_text_parity" in p else "—"
                lines.append(
                    f"| `{slug}` | `{name}` | {p['n']} | {p['outcome_parity']*100:.1f}% | {ans} | {txt} |"
                )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify downstream accuracy, 128K context, thinking, and tool calling.")
    ap.add_argument("--base-url", default=None, help="Single standalone server URL (no hot-swap).")
    ap.add_argument("--hotswap-url", default=None, help="Resident hot-swap server URL.")
    ap.add_argument("--artifacts", nargs="+", default=["starter", "neon-24h-v38-wob-ke12"], help="Artifacts to evaluate.")
    ap.add_argument("--reference", default="starter", help="Reference artifact slug for parity comparison.")
    ap.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES), choices=list(DEFAULT_SUITES))
    ap.add_argument("--gsm8k-n", type=int, default=100)
    ap.add_argument("--humaneval-n", type=int, default=164)
    ap.add_argument("--math500-n", type=int, default=50)
    ap.add_argument("--dataset-cache", type=Path, default=Path("/tmp/ultrafast_zoo_eval_datasets"))
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional path to tokenizer.json for exact 128K calibration.")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    if not args.base_url and not args.hotswap_url:
        ap.error("Specify either --base-url or --hotswap-url")

    base_url = args.hotswap_url or args.base_url
    args.out_dir.mkdir(parents=True, exist_ok=True)

    datasets: Dict[str, List[Dict[str, Any]]] = {}
    if "downstream" in args.suites:
        print(f"[eval] Loading public datasets (cache={args.dataset_cache})...", flush=True)
        datasets = load_datasets(args.dataset_cache, args.gsm8k_n, args.humaneval_n, args.math500_n)
        print(
            f"[eval] Loaded gsm8k={len(datasets['gsm8k'])}, humaneval={len(datasets['humaneval'])}, "
            f"math500={len(datasets['math500'])}",
            flush=True,
        )

    artifacts = args.artifacts if args.hotswap_url else [args.artifacts[0]]
    results: Dict[str, Any] = {}

    for slug in artifacts:
        if args.hotswap_url:
            print(f"\n=== Hot-swapping to {slug} ===", flush=True)
            model_id, switch_s = hotswap_artifact(base_url, slug)
            print(f"[eval] Active model={model_id} (switch={switch_s:.2f}s)", flush=True)
        else:
            model_id = get_active_model(base_url)
            switch_s = 0.0
            print(f"\n=== Evaluating standalone server: {slug} ({model_id}) ===", flush=True)

        art_res: Dict[str, Any] = {"slug": slug, "model_id": model_id, "switch_s": round(switch_s, 3)}

        if "thinking" in args.suites:
            t0 = time.monotonic()
            art_res["thinking"] = run_thinking_suite(base_url, model_id)
            print(
                f"[{slug}] thinking: {art_res['thinking']['passed']}/{art_res['thinking']['n']} "
                f"(format_valid={art_res['thinking']['format_valid']}/{art_res['thinking']['n']}) "
                f"in {time.monotonic() - t0:.1f}s",
                flush=True,
            )

        if "tools" in args.suites:
            t0 = time.monotonic()
            art_res["tools"] = run_tools_suite(base_url, model_id)
            print(
                f"[{slug}] tools: {art_res['tools']['passed']}/{art_res['tools']['n']} "
                f"in {time.monotonic() - t0:.1f}s",
                flush=True,
            )

        if "longctx" in args.suites:
            t0 = time.monotonic()
            art_res["longctx"] = run_longctx_suite(base_url, model_id, args.tokenizer)
            print(
                f"[{slug}] longctx (8K..120K): {art_res['longctx']['passed']}/{art_res['longctx']['n']} "
                f"in {time.monotonic() - t0:.1f}s",
                flush=True,
            )

        if "downstream" in args.suites:
            ds_res: Dict[str, Any] = {}
            if datasets["gsm8k"]:
                t0 = time.monotonic()
                ds_res["gsm8k"] = run_gsm8k(base_url, model_id, datasets["gsm8k"])
                print(
                    f"[{slug}] gsm8k: {ds_res['gsm8k']['correct']}/{ds_res['gsm8k']['n']} "
                    f"({ds_res['gsm8k']['accuracy']*100:.1f}%) in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
            if datasets["humaneval"]:
                t0 = time.monotonic()
                ds_res["humaneval"] = run_humaneval(base_url, model_id, datasets["humaneval"])
                print(
                    f"[{slug}] humaneval: {ds_res['humaneval']['passed']}/{ds_res['humaneval']['n']} "
                    f"({ds_res['humaneval']['pass_at_1']*100:.1f}%) in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
            if datasets["math500"]:
                t0 = time.monotonic()
                ds_res["math500_thinking"] = run_math500_thinking(base_url, model_id, datasets["math500"])
                print(
                    f"[{slug}] math500_thinking: {ds_res['math500_thinking']['correct']}/{ds_res['math500_thinking']['n']} "
                    f"({ds_res['math500_thinking']['accuracy']*100:.1f}%, format_valid={ds_res['math500_thinking']['format_valid']}/{ds_res['math500_thinking']['n']}) "
                    f"in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
            art_res["downstream"] = ds_res

        results[slug] = art_res
        (args.out_dir / f"{slug}.json").write_text(json.dumps(art_res, ensure_ascii=False, indent=2), encoding="utf-8")

    parity_map: Dict[str, Any] = {}
    if args.reference in results:
        ref = results[args.reference]
        for slug, cand in results.items():
            if slug != args.reference:
                parity_map[slug] = compute_parity(ref, cand)

    report = {
        "reference": args.reference,
        "suites": list(args.suites),
        "results": results,
        "parity_vs_reference": parity_map,
    }
    (args.out_dir / "correctness_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = render_markdown(report)
    (args.out_dir / "correctness_report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
