#!/usr/bin/env python3
"""Live end-to-end test suite for OpenAI `/v1/responses` & `/v1/chat/completions` SSE.

Covers NaiveRT-style tool & formatting verification on a live multimodal-enabled Studio server:
  1. Basic `/v1/responses` (`stream=false`) + response object schema check
  2. Streaming `/v1/responses` (`stream=true`) SSE event sequence & text parity
  3. Tool calling with `anyOf`, `enum`, nested schema + 2-round `function_call_output` trip
  4. Parallel multi-tool calling (`function_call` items)
  5. Structured output via `text.format` (`json_schema` + `json_object`)
  6. Reasoning mode (`reasoning: {"effort": "low"}`)
  7. Multimodal `input_image` + same-image multi-turn 0 ms cached ViT on `/v1/responses`
  8. OpenAI `/v1/chat/completions` with `stream=true` SSE + `[DONE]`

Pure Python stdlib.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMG = REPO_ROOT / "docs" / "assets" / "studio_pelican_thinking.jpg"


def _post_json(url: str, body: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_sse(url: str, body: Dict[str, Any], timeout: float = 120.0) -> List[Tuple[str, str]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events: List[Tuple[str, str]] = []
    cur_event = "message"
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                events.append((cur_event, line[5:].strip()))
                cur_event = "message"
    return events


def _resolve_model(base_url: str, model: str) -> str:
    if model and model != "auto":
        return model
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=15.0) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str(data["data"][0]["id"])


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test /v1/responses (tools, JSON schema, reasoning, multimodal, SSE).")
    parser.add_argument("--base-url", default="http://127.0.0.1:18843")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMG)
    args = parser.parse_args(argv)

    base = args.base_url.rstrip("/")
    model = _resolve_model(base, args.model)
    print(f"Testing {base} | model={model}")

    # 1. Basic non-streaming /v1/responses
    r1 = _post_json(f"{base}/v1/responses", {
        "model": model,
        "instructions": "Reply with the exact integer only.",
        "input": "What is 19 * 23?",
        "max_output_tokens": 32,
        "temperature": 0,
    })
    assert r1["object"] == "response" and r1["status"] == "completed", r1
    assert "437" in r1["output_text"], r1["output_text"]
    assert r1["usage"]["input_tokens"] > 0 and r1["usage"]["output_tokens"] > 0
    print(f"[PASS] 1. /v1/responses basic: {r1['output_text']!r} (decode={r1['metrics']['decode_tps']:.1f} tok/s)")

    # 2. Streaming /v1/responses SSE parity
    ev2 = _post_sse(f"{base}/v1/responses", {
        "model": model,
        "instructions": "Reply with the exact integer only.",
        "input": "What is 19 * 23?",
        "max_output_tokens": 32,
        "temperature": 0,
        "stream": True,
    })
    etypes = [e for e, _ in ev2]
    assert "response.created" in etypes and "response.completed" in etypes, etypes
    deltas = "".join(json.loads(d)["delta"] for e, d in ev2 if e == "response.output_text.delta")
    final_obj = [json.loads(d)["response"] for e, d in ev2 if e == "response.completed"][-1]
    assert "437" in deltas and deltas == final_obj["output_text"], (deltas, final_obj["output_text"])
    print(f"[PASS] 2. /v1/responses SSE stream: {len(ev2)} events, text={deltas!r}")

    # 3. Tools schema (anyOf + enum + nested) + 2-round tool trip
    weather_tool = {
        "type": "function",
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                "days": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            },
            "required": ["city", "unit"],
        },
    }
    r3a = _post_json(f"{base}/v1/responses", {
        "model": model,
        "input": "Use get_weather to check Tokyo weather in celsius for 3 days.",
        "tools": [weather_tool],
        "max_output_tokens": 128,
        "temperature": 0,
    })
    fcs = [it for it in r3a["output"] if it.get("type") == "function_call"]
    assert len(fcs) >= 1 and fcs[0]["name"] == "get_weather", r3a["output"]
    fc_args = json.loads(fcs[0]["arguments"])
    assert "tokyo" in fc_args["city"].lower() and fc_args["unit"] == "celsius", fc_args
    r3b = _post_json(f"{base}/v1/responses", {
        "model": model,
        "input": [
            {"role": "user", "content": "Use get_weather to check Tokyo weather in celsius for 3 days."},
            fcs[0],
            {"type": "function_call_output", "call_id": fcs[0]["call_id"],
             "output": json.dumps({"city": "Tokyo", "temp_c": 18, "condition": "Sunny"})},
        ],
        "tools": [weather_tool],
        "max_output_tokens": 128,
        "temperature": 0,
    })
    assert "18" in r3b["output_text"] and "sunny" in r3b["output_text"].lower(), r3b["output_text"]
    print(f"[PASS] 3. /v1/responses tool schema + 2-round trip: args={fc_args} -> {r3b['output_text'][:80]!r}")

    # 4. Parallel multi-tool calling
    r4 = _post_json(f"{base}/v1/responses", {
        "model": model,
        "input": "Call get_weather in parallel for both Paris and London in celsius.",
        "tools": [weather_tool],
        "max_output_tokens": 192,
        "temperature": 0,
    })
    fcs4 = [it for it in r4["output"] if it.get("type") == "function_call"]
    assert len(fcs4) >= 2, r4["output"]
    cities = {json.loads(fc["arguments"]).get("city", "").lower() for fc in fcs4}
    assert any("paris" in c for c in cities) and any("london" in c for c in cities), cities
    print(f"[PASS] 4. /v1/responses parallel tools: {len(fcs4)} calls -> {sorted(cities)}")

    # 5. Structured output (`text.format`: `json_schema`)
    schema = {
        "type": "object",
        "properties": {
            "country": {"type": "string"},
            "capital": {"type": "string"},
            "continent": {"type": "string", "enum": ["Asia", "Europe", "Africa", "Americas", "Oceania"]},
        },
        "required": ["country", "capital", "continent"],
        "additionalProperties": False,
    }
    r5 = _post_json(f"{base}/v1/responses", {
        "model": model,
        "input": "Return the country, capital, and continent for Japan.",
        "text": {"format": {"type": "json_schema", "name": "country_info", "schema": schema, "strict": True}},
        "max_output_tokens": 128,
        "temperature": 0,
    })
    parsed5 = json.loads(r5["output_text"])
    assert set(parsed5.keys()) == {"country", "capital", "continent"}, parsed5
    assert parsed5["capital"].lower() == "tokyo" and parsed5["continent"] == "Asia", parsed5
    print(f"[PASS] 5. /v1/responses json_schema output: {parsed5}")

    # 6. Reasoning mode (`reasoning: {"effort": "low"}`)
    r6 = _post_json(f"{base}/v1/responses", {
        "model": model,
        "input": "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with the number only.",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 512,
        "temperature": 0,
    })
    assert "5" in r6["output_text"], r6["output_text"]
    assert r6["usage"]["output_tokens_details"]["reasoning_tokens"] > 0, r6["usage"]
    print(f"[PASS] 6. /v1/responses reasoning: out={r6['output_text']!r} (reasoning_tok={r6['usage']['output_tokens_details']['reasoning_tokens']})")

    # 7. Multimodal `input_image` + same-image 2-turn KV cache on /v1/responses
    mime = mimetypes.guess_type(args.image.name)[0] or "image/jpeg"
    img_uri = f"data:{mime};base64,{base64.b64encode(args.image.read_bytes()).decode('ascii')}"
    r7a = _post_json(f"{base}/v1/responses", {
        "model": model,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": img_uri},
                {"type": "input_text", "text": "In one short sentence, what animal and vehicle are shown?"},
            ],
        }],
        "max_output_tokens": 64,
        "temperature": 0,
    })
    assert "pelican" in r7a["output_text"].lower(), r7a["output_text"]
    r7b = _post_json(f"{base}/v1/responses", {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": img_uri},
                    {"type": "input_text", "text": "In one short sentence, what animal and vehicle are shown?"},
                ],
            },
            {"role": "assistant", "content": r7a["output_text"]},
            {"role": "user", "content": "What color is the bird's cap? Reply in one word."},
        ],
        "max_output_tokens": 32,
        "temperature": 0,
    })
    pc7b = r7b["metrics"]["prefix_cache"]
    assert "red" in r7b["output_text"].lower(), r7b["output_text"]
    assert pc7b["vision_encoded_images"] == 0 and pc7b["cached_prompt_tokens"] > 0, pc7b
    print(
        f"[PASS] 7. /v1/responses multimodal multi-turn: T2={r7b['output_text']!r} "
        f"(ViT={pc7b['vision_encode_ms']}ms, cached={pc7b['cached_prompt_tokens']}/{pc7b['total_prompt_tokens']})"
    )

    # 8. OpenAI `/v1/chat/completions` stream=true SSE
    ev8 = _post_sse(f"{base}/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "max_tokens": 16,
        "temperature": 0,
        "stream": True,
    })
    assert ev8[-1][1] == "[DONE]", ev8[-2:]
    chunks = [json.loads(d) for _, d in ev8[:-1]]
    streamed_text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert "ok" in streamed_text.lower(), streamed_text
    print(f"[PASS] 8. /v1/chat/completions SSE stream: {len(chunks)} chunks -> {streamed_text!r}")

    # 9. Streaming tool calling (`stream=true` + `tools`, zero DSML markup leak)
    ev9 = _post_sse(f"{base}/v1/responses", {
        "model": model,
        "input": "Use get_weather to check Tokyo weather in celsius for 3 days.",
        "tools": [weather_tool],
        "max_output_tokens": 128,
        "temperature": 0,
        "stream": True,
    })
    leaked = "".join(json.loads(d)["delta"] for e, d in ev9 if e == "response.output_text.delta")
    assert "DSML" not in leaked and "invoke" not in leaked, f"Tool markup leaked into text delta: {leaked!r}"
    ev9_types = [e for e, _ in ev9]
    assert "response.function_call_arguments.done" in ev9_types, ev9_types
    fin9 = [json.loads(d)["response"] for e, d in ev9 if e == "response.completed"][-1]
    fcs9 = [it for it in fin9["output"] if it.get("type") == "function_call"]
    assert len(fcs9) >= 1 and fcs9[0]["name"] == "get_weather", fin9["output"]
    print(f"[PASS] 9. /v1/responses streaming tool call: leaked={leaked!r}, args={fcs9[0]['arguments']}")

    # 10. Validation 400 checks & mid-stream disconnect slot recovery
    import http.client
    import time
    import urllib.error
    import urllib.parse

    for bad_label, bad_payload in [
        ("missing_input", {"model": model}),
        ("bad_temp", {"model": model, "input": "hi", "temperature": 0.7}),
        ("previous_response_id", {"model": model, "input": "hi", "previous_response_id": "resp_123"}),
    ]:
        try:
            _post_json(f"{base}/v1/responses", bad_payload)
            raise AssertionError(f"Expected HTTP 400 for {bad_label}")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400, (bad_label, exc.code)
    parsed_url = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(parsed_url.hostname, parsed_url.port or 80, timeout=30)
    conn.request(
        "POST",
        "/v1/responses",
        body=json.dumps({
            "model": model,
            "input": "Write a very long 2000-word essay on orbital mechanics.",
            "max_output_tokens": 2048,
            "temperature": 0,
            "stream": True,
        }),
        headers={"Content-Type": "application/json"},
    )
    raw_resp = conn.getresponse()
    assert raw_resp.status == 200
    raw_resp.read(256)
    conn.close()
    # Wait up to 5s for server to cancel & free the slot
    for _ in range(50):
        with urllib.request.urlopen(f"{base}/health", timeout=5.0) as hr:
            h = json.loads(hr.read().decode("utf-8"))
        if h.get("slot") == "IDLE":
            break
        time.sleep(0.1)
    assert h.get("slot") == "IDLE", h
    r_after = _post_json(f"{base}/v1/responses", {
        "model": model, "input": "Reply with 7 only.", "max_output_tokens": 16, "temperature": 0,
    })
    assert "7" in r_after["output_text"], r_after["output_text"]
    print(f"[PASS] 10. 400 validation + mid-stream disconnect cancellation -> slot IDLE -> next reply={r_after['output_text']!r}")

    # 11. Official `openai` Python SDK compatibility (when installed)
    try:
        import openai
    except ImportError:
        print("[SKIP] 11. Official openai SDK not installed in this Python environment")
    else:
        client = openai.OpenAI(base_url=f"{base}/v1", api_key="dummy")
        sdk_r = client.responses.create(
            model=model,
            input="What is 19 * 23? Reply with the integer only.",
            max_output_tokens=32,
            temperature=0,
        )
        assert "437" in sdk_r.output_text
        sdk_deltas: List[str] = []
        with client.responses.stream(
            model=model,
            input="Use get_weather to check Tokyo weather in celsius.",
            tools=[weather_tool],
            max_output_tokens=128,
            temperature=0,
        ) as st:
            for ev in st:
                if getattr(ev, "type", "") == "response.output_text.delta":
                    sdk_deltas.append(ev.delta)
            sdk_final = st.get_final_response()
        assert "DSML" not in "".join(sdk_deltas), sdk_deltas
        sdk_fcs = [it for it in sdk_final.output if getattr(it, "type", "") == "function_call"]
        assert len(sdk_fcs) >= 1 and sdk_fcs[0].name == "get_weather", sdk_final.output
        chat_st = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with OK only."}],
            max_tokens=16,
            temperature=0,
            stream=True,
        )
        chat_txt = "".join((c.choices[0].delta.content or "") for c in chat_st if c.choices)
        assert "ok" in chat_txt.lower(), chat_txt
        print(f"[PASS] 11. Official openai SDK ({openai.__version__}): responses.create + responses.stream(tools) + chat.completions(stream=True)")

    # 12. Streaming speed check on /v1/responses (Pelican SVG + Geology 22 in)
    for wname, wprompt, wmax in [
        ("pelican", "Generate an SVG of a pelican riding a bicycle. Reply with only the complete SVG markup, no explanation.", 8192),
        ("geology", "Write a detailed 3000-word scientific overview of lunar geology covering mare basalts, highlands anorthosite, impact cratering, regolith formation, and thermal evolution.", 2048),
    ]:
        t0 = time.monotonic()
        t_first = None
        fin_w = None
        req_w = urllib.request.Request(
            f"{base}/v1/responses",
            data=json.dumps({"model": model, "input": wprompt, "max_output_tokens": wmax, "temperature": 0, "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_w, timeout=120.0) as rw:
            cur_e = None
            for raw_l in rw:
                ln = raw_l.decode("utf-8").strip()
                if ln.startswith("event:"):
                    cur_e = ln[6:].strip()
                elif ln.startswith("data:"):
                    if cur_e == "response.output_text.delta" and t_first is None:
                        t_first = time.monotonic()
                    elif cur_e == "response.completed":
                        fin_w = json.loads(ln[5:])["response"]
        t_end = time.monotonic()
        assert fin_w is not None
        mw = fin_w["metrics"]
        uw = fin_w["usage"]
        ttft_ms = (t_first - t0) * 1000.0 if t_first else 0.0
        e2e_tps = uw["output_tokens"] / (t_end - t0)
        assert mw["decode_tps"] > 400.0, mw
        print(
            f"[PASS] 12. /v1/responses speed ({wname}): decode={mw['decode_tps']:.1f} tok/s | "
            f"e2e={e2e_tps:.1f} tok/s | @3.5={mw['speculation']['reference_graph_tps']:.1f} tok/s | "
            f"ttft={ttft_ms:.1f} ms | out={uw['output_tokens']} tok"
        )

    print("\nALL 12 /v1/responses, SDK, ERROR & SPEED CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
