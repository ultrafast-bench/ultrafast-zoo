"""OpenAI Responses API (`/v1/responses`) & Chat Completions SSE streaming adapters.

Supports:
  - `POST /v1/responses` (both `stream: false` JSON and `stream: true` SSE)
    - `input` as plain string or list of message / `function_call` / `function_call_output` items
    - Multimodal content parts: `input_text`, `output_text`, `text`, `input_image`, `image_url`, `image`
    - `instructions` -> system message
    - `max_output_tokens`, `reasoning` (`effort`), `tools` (flat or nested function schemas)
    - Returns spec-compatible `response` objects with `output`, `output_text`, `usage`, and `metrics`
  - `POST /v1/chat/completions` with `stream: true` (`chat.completion.chunk` SSE + `[DONE]`)
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple


_EFFORT_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}


def _normalize_tool(tool: Any) -> Dict[str, Any]:
    if not isinstance(tool, dict):
        raise ValueError("Each tool must be an object")
    if tool.get("type") == "function" and "function" not in tool and isinstance(tool.get("name"), str):
        fn: Dict[str, Any] = {"name": tool["name"]}
        if "description" in tool and tool["description"] is not None:
            fn["description"] = tool["description"]
        if "parameters" in tool and tool["parameters"] is not None:
            fn["parameters"] = tool["parameters"]
        if "strict" in tool:
            fn["strict"] = tool["strict"]
        return {"type": "function", "function": fn}
    return tool


def _normalize_content_parts(content: Any, role: str) -> Any:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"Unsupported content type for role '{role}'")
    blocks: List[Dict[str, Any]] = []
    has_image = False
    for part in content:
        if isinstance(part, str):
            blocks.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            raise ValueError("Content parts must be JSON objects")
        ptype = part.get("type")
        if ptype in ("input_text", "output_text", "text"):
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError(f"Content part '{ptype}' requires string 'text'")
            blocks.append({"type": "text", "text": text})
        elif ptype == "input_image":
            if role != "user":
                raise ValueError("input_image is only supported for role 'user'")
            img_url = part.get("image_url")
            url = None
            if isinstance(img_url, str) and img_url:
                url = img_url
            elif isinstance(img_url, dict) and isinstance(img_url.get("url"), str) and img_url["url"]:
                url = img_url["url"]
            elif isinstance(part.get("url"), str) and part["url"]:
                url = part["url"]
            if url:
                has_image = True
                blocks.append({"type": "image_url", "image_url": {"url": url}})
            elif isinstance(part.get("source"), dict):
                has_image = True
                blocks.append({"type": "image", "source": part["source"]})
            else:
                raise ValueError("input_image requires 'image_url' (data URI or https:// URL)")
        elif ptype == "image_url":
            if role != "user":
                raise ValueError("image_url is only supported for role 'user'")
            iu = part.get("image_url")
            url = iu if isinstance(iu, str) else (iu.get("url") if isinstance(iu, dict) else None)
            if not isinstance(url, str) or not url:
                raise ValueError("image_url part requires a non-empty url")
            has_image = True
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        elif ptype == "image":
            if role != "user":
                raise ValueError("image is only supported for role 'user'")
            src = part.get("source")
            if not isinstance(src, dict) or not (src.get("data") or src.get("url")):
                raise ValueError("image part requires source.data or source.url")
            has_image = True
            blocks.append({"type": "image", "source": src})
        elif ptype in ("reasoning_text", "summary_text"):
            # Ignored during stateless prompt replay
            continue
        else:
            raise ValueError(f"Unsupported Responses content part type: {ptype}")
    if role == "user" and has_image:
        return blocks
    return "".join(b["text"] for b in blocks if b.get("type") == "text")


def responses_to_chat_request(body: Any) -> Tuple[Dict[str, Any], bool]:
    """Translate an OpenAI `/v1/responses` JSON payload into `(chat_request, stream)`."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("stream must be a boolean")

    if body.get("previous_response_id"):
        raise ValueError("previous_response_id is not supported on this stateless server; pass full input history")

    temp = body.get("temperature", 0)
    if temp is None:
        temp = 0

    budget = body.get("max_output_tokens")
    if budget is None:
        budget = body.get("max_tokens", 1024)

    messages: List[Dict[str, Any]] = []
    instructions = body.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            raise ValueError("instructions must be a string")
        if instructions:
            messages.append({"role": "system", "content": instructions})

    inp = body.get("input")
    if inp is None:
        raise ValueError("Responses request requires 'input'")
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        if not inp:
            raise ValueError("input array must be non-empty")
        for item in inp:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                raise ValueError("Each item in input must be a string or object")
            itype = item.get("type")
            if itype == "function_call_output":
                call_id = item.get("call_id")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("function_call_output requires string call_id")
                out_val = item.get("output", "")
                if not isinstance(out_val, str):
                    out_val = json.dumps(out_val, ensure_ascii=False)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": out_val})
                continue
            if itype == "function_call":
                call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                name = item.get("name")
                arguments = item.get("arguments", "{}")
                if not isinstance(name, str) or not name:
                    raise ValueError("function_call requires string name")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                tc = {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
                if messages and messages[-1]["role"] == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(tc)
                else:
                    messages.append({"role": "assistant", "content": "", "tool_calls": [tc]})
                continue
            if itype == "reasoning":
                continue
            if itype not in (None, "message"):
                raise ValueError(f"Unsupported input item type: {itype}")
            role = item.get("role")
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported message role: {role}")
            norm_content = _normalize_content_parts(item.get("content", ""), role)
            msg: Dict[str, Any] = {"role": role, "content": norm_content}
            if role == "tool" and item.get("tool_call_id"):
                msg["tool_call_id"] = item["tool_call_id"]
            messages.append(msg)
    else:
        raise ValueError("input must be a string or an array of input items")

    chat_body: Dict[str, Any] = {
        "model": body.get("model"),
        "messages": messages,
        "max_tokens": budget,
        "temperature": temp,
        "stream": False,
    }

    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict):
        eff = reasoning.get("effort")
        if eff is not None and eff != "none":
            chat_body["thinking_mode"] = "thinking"
            if isinstance(eff, int) and not isinstance(eff, bool):
                chat_body["reasoning_effort"] = eff
            elif isinstance(eff, str) and eff.lower() in _EFFORT_MAP:
                chat_body["reasoning_effort"] = _EFFORT_MAP[eff.lower()]
            else:
                raise ValueError(f"Unsupported reasoning.effort: {eff!r}")
    if "thinking_mode" in body and body["thinking_mode"] is not None:
        chat_body["thinking_mode"] = body["thinking_mode"]
    if "reasoning_effort" in body and body["reasoning_effort"] is not None:
        eff = body["reasoning_effort"]
        chat_body["reasoning_effort"] = _EFFORT_MAP.get(eff.lower(), eff) if isinstance(eff, str) else eff

    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise ValueError("tools must be an array")
        chat_body["tools"] = [_normalize_tool(t) for t in tools]

    # Optional OpenAI Responses `text.format` (`json_object` / `json_schema`):
    # Without mutating archived static-CUDA-graph kernels with per-token xgrammar bitmasks,
    # inject strict JSON formatting instructions into the system prompt so DeepSeek-V4.1-Flash
    # emits schema-conforming JSON cleanly.
    text_cfg = body.get("text")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict):
        fmt = text_cfg["format"]
        ftype = fmt.get("type")
        if ftype == "json_object":
            fmt_note = "Respond with a single valid JSON object only, without markdown fences or commentary."
        elif ftype == "json_schema":
            schema_obj = fmt.get("schema")
            schema_name = fmt.get("name", "response")
            if not isinstance(schema_obj, dict):
                raise ValueError("text.format.schema must be a JSON Schema object")
            fmt_note = (
                f"Respond with a single valid JSON object strictly conforming to the JSON Schema '{schema_name}' "
                f"(no markdown fences, no extra keys or prose):\n{json.dumps(schema_obj, ensure_ascii=False)}"
            )
        elif ftype in (None, "text"):
            fmt_note = None
        else:
            raise ValueError(f"Unsupported text.format.type: {ftype}")
        if fmt_note:
            if messages and messages[0]["role"] == "system":
                messages[0] = dict(messages[0], content=(messages[0]["content"] + "\n\n" + fmt_note).strip())
            else:
                messages.insert(0, {"role": "system", "content": fmt_note})

    return chat_body, stream


def chat_result_to_response(result: Dict[str, Any], response_id: Optional[str] = None) -> Dict[str, Any]:
    """Convert an internal OpenAI chat completion dict into an OpenAI Responses API object."""
    rid = response_id or ("resp_" + uuid.uuid4().hex[:24])
    choice = result["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content")
    tool_calls = msg.get("tool_calls") or []
    finish_reason = choice.get("finish_reason", "stop")

    output: List[Dict[str, Any]] = []
    if reasoning_content:
        output.append({
            "id": "rs_" + uuid.uuid4().hex[:24],
            "type": "reasoning",
            "status": "completed",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": reasoning_content}],
        })

    msg_id = "msg_" + rid.removeprefix("resp_")
    if content or not tool_calls:
        output.append({
            "id": msg_id,
            "type": "message",
            "status": "completed" if finish_reason != "length" else "incomplete",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content, "annotations": []}],
        })

    for tc in tool_calls:
        fn = tc.get("function") or {}
        output.append({
            "id": "fc_" + uuid.uuid4().hex[:24],
            "type": "function_call",
            "status": "completed",
            "call_id": tc.get("id") or ("call_" + uuid.uuid4().hex[:12]),
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments", "{}"),
        })

    usage = result.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    status = "incomplete" if finish_reason == "length" else "completed"

    resp: Dict[str, Any] = {
        "id": rid,
        "object": "response",
        "created_at": int(result.get("created") or time.time()),
        "status": status,
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "model": result.get("model", ""),
        "output": output,
        "output_text": content,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "input_tokens_details": {"cached_tokens": int(cached)},
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "output_tokens_details": {"reasoning_tokens": int(reasoning_tokens)},
            "total_tokens": int(usage.get("total_tokens", 0)),
        },
        "metrics": result.get("metrics"),
    }
    return resp


_DSML_MARKER = "<\uff5cDSML\uff5c"


def _split_dsml_stream_buf(buf: str) -> Tuple[str, str, bool]:
    """Split buffered text into `(safe_to_emit, remainder, entered_dsml)`.

    Holds back only a trailing prefix that could start DeepSeek's DSML tool-call tag
    (`<\uff5cDSML\uff5c`), so normal prose still streams immediately while tool-call markup
    never leaks into `output_text.delta` / `delta.content`.
    """
    idx = buf.find(_DSML_MARKER)
    if idx != -1:
        return buf[:idx].rstrip("\n"), "", True
    # Hold back up to len(_DSML_MARKER) - 1 trailing chars if they match a prefix of _DSML_MARKER
    max_hold = min(len(buf), len(_DSML_MARKER) - 1)
    for k in range(max_hold, 0, -1):
        if _DSML_MARKER.startswith(buf[-k:]):
            return buf[:-k], buf[-k:], False
    # Also hold a trailing single/double newline right before a potential DSML tag
    if buf.endswith("\n\n"):
        return buf[:-2], "\n\n", False
    if buf.endswith("\n"):
        return buf[:-1], "\n", False
    return buf, "", False


class ResponseStream:
    """SSE stream formatter for `POST /v1/responses` (`stream: true`)."""

    def __init__(self, handler: Any, tokenizer: Any, eos: int, end_think: int, mode: str, has_tools: bool = False):
        from tokenizers.decoders import DecodeStream

        self.handler = handler
        self.tokenizer = tokenizer
        self.eos = eos
        self.end_think = end_think
        self.thinking = mode == "thinking"
        self.has_tools = has_tools
        self.decoder = DecodeStream(skip_special_tokens=True)
        self.think_decoder = DecodeStream(skip_special_tokens=True)
        self.emitted = ""
        self._tool_buf = ""
        self._in_dsml = False
        self.seq = 0
        self.response_id = ""
        self.msg_id = ""
        self.model = ""
        self.created_at = int(time.time())
        self.msg_item_started = False

    def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        data = dict(payload)
        data["type"] = event_type
        data["sequence_number"] = self.seq
        self.seq += 1
        raw = json.dumps(data, ensure_ascii=False)
        self.handler.wfile.write(f"event: {event_type}\ndata: {raw}\n\n".encode("utf-8"))
        self.handler.wfile.flush()

    def _ensure_message_item(self) -> None:
        if self.msg_item_started:
            return
        self.msg_item_started = True
        self._emit("response.output_item.added", {
            "output_index": 0,
            "item": {
                "id": self.msg_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        })
        self._emit("response.content_part.added", {
            "item_id": self.msg_id,
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        })

    def start(self, model: str, prompt_count: int, request_id: str) -> None:
        self.model = model
        self.created_at = int(time.time())
        self.response_id = "resp_" + request_id.removeprefix("msg_")
        self.msg_id = "msg_" + request_id.removeprefix("msg_")
        self.handler.send_response(200)
        self.handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.handler.send_header("Cache-Control", "no-store")
        self.handler.send_header("X-Accel-Buffering", "no")
        self.handler.end_headers()
        base = {
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "model": model,
            "output": [],
            "usage": None,
        }
        self._emit("response.created", {"response": base})
        self._emit("response.in_progress", {"response": base})

    def batch(self, ids: List[int], metrics: Dict[str, Any]) -> None:
        text_pieces: List[str] = []
        think_pieces: List[str] = []
        for token in ids:
            if token == self.eos:
                break
            if self.thinking:
                if token == self.end_think:
                    self.thinking = False
                else:
                    piece = self.think_decoder.step(self.tokenizer, token)
                    if piece:
                        think_pieces.append(piece)
                continue
            piece = self.decoder.step(self.tokenizer, token)
            if piece:
                text_pieces.append(piece)
        if think_pieces:
            self._emit("response.reasoning_text.delta", {
                "item_id": "rs_" + self.response_id.removeprefix("resp_"),
                "output_index": 0,
                "content_index": 0,
                "delta": "".join(think_pieces),
            })
        if text_pieces and not self._in_dsml:
            raw_delta = "".join(text_pieces)
            if self.has_tools:
                safe, self._tool_buf, entered = _split_dsml_stream_buf(self._tool_buf + raw_delta)
                if entered:
                    self._in_dsml = True
                delta = safe
            else:
                delta = raw_delta
            if delta:
                self._ensure_message_item()
                self.emitted += delta
                self._emit("response.output_text.delta", {
                    "item_id": self.msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": delta,
                })

    def finish(self, result: Dict[str, Any]) -> None:
        final_resp = chat_result_to_response(result, response_id=self.response_id)
        full = final_resp["output_text"]
        has_msg_item = any(it.get("type") == "message" for it in final_resp["output"])
        if full.startswith(self.emitted):
            rest = full[len(self.emitted):]
        else:
            rest = ""
        if rest or (has_msg_item and not self.msg_item_started):
            self._ensure_message_item()
        if rest:
            self.emitted += rest
            self._emit("response.output_text.delta", {
                "item_id": self.msg_id,
                "output_index": 0,
                "content_index": 0,
                "delta": rest,
            })
        if self.msg_item_started:
            self._emit("response.output_text.done", {
                "item_id": self.msg_id,
                "output_index": 0,
                "content_index": 0,
                "text": full,
            })
            self._emit("response.content_part.done", {
                "item_id": self.msg_id,
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": full, "annotations": []},
            })
            self._emit("response.output_item.done", {
                "output_index": 0,
                "item": {
                    "id": self.msg_id,
                    "type": "message",
                    "status": final_resp["status"],
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": full, "annotations": []}],
                },
            })
        fc_idx = 1 if self.msg_item_started else 0
        for item in final_resp["output"]:
            if item.get("type") == "function_call":
                args_str = item.get("arguments", "{}")
                self._emit("response.output_item.added", {"output_index": fc_idx, "item": dict(item, arguments="", status="in_progress")})
                if args_str:
                    self._emit("response.function_call_arguments.delta", {
                        "item_id": item["id"],
                        "output_index": fc_idx,
                        "delta": args_str,
                    })
                self._emit("response.function_call_arguments.done", {
                    "item_id": item["id"],
                    "output_index": fc_idx,
                    "arguments": args_str,
                })
                self._emit("response.output_item.done", {"output_index": fc_idx, "item": item})
                fc_idx += 1
        self._emit("response.completed", {"response": final_resp})

    def error(self, message: str) -> None:
        self._emit("error", {"error": {"type": "server_error", "message": message}})


class ChatCompletionStream:
    """SSE stream formatter for `POST /v1/chat/completions` (`stream: true`)."""

    def __init__(self, handler: Any, tokenizer: Any, eos: int, end_think: int, mode: str, has_tools: bool = False):
        from tokenizers.decoders import DecodeStream

        self.handler = handler
        self.tokenizer = tokenizer
        self.eos = eos
        self.end_think = end_think
        self.thinking = mode == "thinking"
        self.has_tools = has_tools
        self.decoder = DecodeStream(skip_special_tokens=True)
        self.think_decoder = DecodeStream(skip_special_tokens=True)
        self.emitted = ""
        self._tool_buf = ""
        self._in_dsml = False
        self.chunk_id = ""
        self.model = ""
        self.created = int(time.time())
        self.sent_role = False

    def _chunk(self, delta: Dict[str, Any], finish_reason: Optional[str] = None,
               usage: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Any]] = None) -> None:
        obj: Dict[str, Any] = {
            "id": self.chunk_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            obj["usage"] = usage
        if metrics is not None:
            obj["metrics"] = metrics
        raw = json.dumps(obj, ensure_ascii=False)
        self.handler.wfile.write(f"data: {raw}\n\n".encode("utf-8"))
        self.handler.wfile.flush()

    def start(self, model: str, prompt_count: int, request_id: str) -> None:
        self.model = model
        self.created = int(time.time())
        self.chunk_id = "chatcmpl-" + request_id.removeprefix("msg_")
        self.handler.send_response(200)
        self.handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.handler.send_header("Cache-Control", "no-store")
        self.handler.send_header("X-Accel-Buffering", "no")
        self.handler.end_headers()
        self.sent_role = True
        self._chunk({"role": "assistant", "content": ""})

    def batch(self, ids: List[int], metrics: Dict[str, Any]) -> None:
        text_pieces: List[str] = []
        think_pieces: List[str] = []
        for token in ids:
            if token == self.eos:
                break
            if self.thinking:
                if token == self.end_think:
                    self.thinking = False
                else:
                    piece = self.think_decoder.step(self.tokenizer, token)
                    if piece:
                        think_pieces.append(piece)
                continue
            piece = self.decoder.step(self.tokenizer, token)
            if piece:
                text_pieces.append(piece)
        delta: Dict[str, Any] = {}
        if think_pieces:
            delta["reasoning_content"] = "".join(think_pieces)
        if text_pieces and not self._in_dsml:
            raw_t = "".join(text_pieces)
            if self.has_tools:
                safe, self._tool_buf, entered = _split_dsml_stream_buf(self._tool_buf + raw_t)
                if entered:
                    self._in_dsml = True
                t = safe
            else:
                t = raw_t
            if t:
                self.emitted += t
                delta["content"] = t
        if delta:
            self._chunk(delta)

    def finish(self, result: Dict[str, Any]) -> None:
        choice = result["choices"][0]
        full = choice["message"].get("content") or ""
        if full.startswith(self.emitted):
            rest = full[len(self.emitted):]
            if rest:
                self._chunk({"content": rest})
        tcs = choice["message"].get("tool_calls")
        if tcs:
            self._chunk({
                "tool_calls": [
                    {"index": i, "id": tc.get("id"), "type": tc.get("type", "function"), "function": tc.get("function")}
                    for i, tc in enumerate(tcs)
                ]
            })
        self._chunk({}, finish_reason=choice.get("finish_reason", "stop"),
                    usage=result.get("usage"), metrics=result.get("metrics"))
        self.handler.wfile.write(b"data: [DONE]\n\n")
        self.handler.wfile.flush()

    def error(self, message: str) -> None:
        raw = json.dumps({"error": {"type": "server_error", "message": message}}, ensure_ascii=False)
        self.handler.wfile.write(f"data: {raw}\n\n".encode("utf-8"))
        self.handler.wfile.flush()
