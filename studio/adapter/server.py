"""Expose the archived runtime's file queue as a local text chat endpoint."""
import json
import logging
import mimetypes
import os
import sys
import threading
import time
import types
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tokenizers import Tokenizer
from limits import CONTEXT, MAX_OUTPUT
from responses_api import ChatCompletionStream, ResponseStream, chat_result_to_response, responses_to_chat_request
from studio_messages import MessageStream, chat_request
from vision_runtime import expand_vl_prompt, load_vision_config

sys.path.insert(0, "/data/ckpt/encoding")
from encoding import encode_messages, eos_token, thinking_end_token
try:
    from encoding import tokenize_prompt as _encode_tokenize_prompt
except ImportError:
    _encode_tokenize_prompt = None
try:
    from encoding import parse_message_from_completion_text as _parse_completion_text
except ImportError:
    _parse_completion_text = None

MODEL = "deepseek-v4.1-flash-" + os.environ.get("STUDIO_LABEL", "local")
ENGINE = Path(os.environ.get("STUDIO_ENGINE_DIR", "/tmp/engine"))
HOTSWAP_ENABLED = os.environ.get("STUDIO_HOTSWAP", "0") == "1"
RUNTIME_LOCKED_ENV = os.environ.get("STUDIO_LOCK_RUNTIME", "0") == "1"
STUDIO = Path(__file__).resolve().parent / "naivert"
NATIVE = Path(__file__).resolve().parent / "studio"
ASSETS = {"/" + p.relative_to(NATIVE).as_posix(): p for p in NATIVE.rglob("*") if p.is_file()}
CKPT_DIR = Path(os.environ.get("NMB_CKPT", "/data/ckpt"))
VISION_CFG = load_vision_config(CKPT_DIR) if os.environ.get("STUDIO_VISION", "1") == "1" else None
TOKENIZER = Tokenizer.from_file(str(CKPT_DIR / "tokenizer.json"))
EOS = TOKENIZER.token_to_id(eos_token)
END_THINK = TOKENIZER.token_to_id(thinking_end_token)
assert EOS is not None and END_THINK is not None
SLOT = threading.Lock()
active_meter = None
CREATED = int(time.time())


def read_active_state():
    state_file = ENGINE / "ACTIVE.json"
    if state_file.is_file():
        try:
            return json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    commit = os.environ.get("STUDIO_RUNTIME_COMMIT", "")
    short = os.environ.get("STUDIO_LABEL", commit[:8] or "local")
    return {
        "active": {
            "slug": short,
            "short_commit": short,
            "commit": commit,
            "model_id": MODEL,
        },
        "hotswap_enabled": HOTSWAP_ENABLED,
        "switch_count": 0,
        "switch_history": [],
        "available_artifacts": [],
    }


def is_runtime_locked(state=None):
    if RUNTIME_LOCKED_ENV or (ENGINE / "LOCKED").is_file():
        return True
    if state is None:
        state = read_active_state()
    return bool(state.get("runtime_locked"))


def active_model_id():
    return read_active_state()["active"]["model_id"]


def active_commit():
    return read_active_state()["active"].get("commit") or os.environ.get("STUDIO_RUNTIME_COMMIT", "")


def parse_request(body):
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    fields = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "stream", "n",
              "thinking_mode", "reasoning_effort", "tools"}
    unknown = set(body) - fields
    if unknown:
        raise ValueError("Unsupported parameters: " + ", ".join(sorted(unknown)))
    cur_model = active_model_id()
    req_model = body.get("model")
    if req_model != cur_model and not (HOTSWAP_ENABLED and req_model in ("active", "auto")):
        raise ValueError("model must be " + cur_model)
    if not isinstance(body.get("stream", False), bool):
        raise ValueError("stream must be a boolean")
    if body.get("temperature", 0) != 0 or body.get("n", 1) != 1:
        raise ValueError("This engine only supports temperature=0 and n=1")
    effort = body.get("reasoning_effort")
    mode = body.get("thinking_mode", "thinking" if effort is not None else "chat")
    if mode not in ("chat", "thinking"):
        raise ValueError("thinking_mode must be 'chat' or 'thinking'")
    if effort is not None:
        if mode != "thinking" or not (effort in ("low", "high", "max") or
                                       (type(effort) is int and 1 <= effort <= 100)):
            raise ValueError("reasoning_effort requires thinking mode and must be low, high, max, or integer 1-100")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("Specify only one of max_tokens or max_completion_tokens")
    budget = body.get("max_completion_tokens", body.get("max_tokens", 128))
    if type(budget) is not int or not 1 <= budget <= MAX_OUTPUT:
        raise ValueError(f"Output limit must be an integer between 1 and {MAX_OUTPUT}")
    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
            raise ValueError("tools must be an array of objects")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    norm_messages = []
    has_multimodal = False
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise ValueError("Each message must include a role")
        role = m["role"]
        if role == "system":
            if not set(m).issubset({"role", "content", "tools"}) or not isinstance(m.get("content", ""), str):
                raise ValueError("system messages must have string content")
            norm_messages.append(dict(m))
        elif role == "user":
            if not set(m).issubset({"role", "content", "tools"}):
                raise ValueError("user message contains unsupported fields")
            content = m.get("content", "")
            if isinstance(content, str):
                norm_messages.append(dict(m))
            elif isinstance(content, list):
                norm_blocks = []
                msg_has_img = False
                for blk in content:
                    if not isinstance(blk, dict):
                        raise ValueError("user content list items must be objects")
                    btype = blk.get("type")
                    if btype == "text" and isinstance(blk.get("text"), str):
                        norm_blocks.append({"type": "text", "text": blk["text"]})
                    elif btype in ("image", "image_url"):
                        msg_has_img = True
                        norm_blocks.append(blk)
                    else:
                        raise ValueError(f"Unsupported user content block type: {btype}")
                if msg_has_img:
                    has_multimodal = True
                    item = dict(m)
                    item["content"] = norm_blocks
                    norm_messages.append(item)
                else:
                    item = dict(m)
                    item["content"] = "".join(b["text"] for b in norm_blocks)
                    norm_messages.append(item)
            else:
                raise ValueError("user message content must be a string or content-block array")
        elif role == "assistant":
            if not set(m).issubset({"role", "content", "tool_calls", "reasoning_content"}):
                raise ValueError("assistant message contains unsupported fields")
            if m.get("content") is not None and not isinstance(m.get("content"), str):
                raise ValueError("assistant content must be a string or null")
            if "tool_calls" in m and m["tool_calls"] is not None and not isinstance(m["tool_calls"], list):
                raise ValueError("assistant tool_calls must be an array")
            item = dict(m)
            if item.get("content") is None:
                item["content"] = ""
            norm_messages.append(item)
        elif role == "tool":
            if not set(m).issubset({"role", "content", "tool_call_id", "name"}) or not isinstance(m.get("content"), str):
                raise ValueError("tool messages must have string content")
            norm_messages.append(dict(m))
        else:
            raise ValueError("Only system, user, assistant, and tool roles are supported")
    if norm_messages[-1]["role"] not in ("user", "tool"):
        raise ValueError("The last message must have role 'user' or 'tool'")
    if tools:
        if norm_messages[0]["role"] == "system":
            norm_messages[0] = dict(norm_messages[0], tools=tools)
        else:
            norm_messages.insert(0, {"role": "system", "content": "", "tools": tools})
    vl_payload = None
    try:
        if has_multimodal:
            if VISION_CFG is None:
                raise ValueError("Vision input is not enabled for this checkpoint")
            prompt, media_data = encode_messages(
                norm_messages, thinking_mode=mode, reasoning_effort=effort, return_multi_modal_data=True
            )
            if _encode_tokenize_prompt is not None:
                base_ids = _encode_tokenize_prompt(prompt, types.SimpleNamespace(backend_tokenizer=TOKENIZER))
            else:
                base_ids = TOKENIZER.encode(prompt, add_special_tokens=False).ids
            images = (media_data or {}).get("images") or []
            ids, cache_keys, vl_items = expand_vl_prompt(base_ids, images, VISION_CFG, allow_local_path=False)
            if vl_items:
                vl_payload = {"cache_keys": cache_keys, "vl_items": vl_items}
        else:
            prompt = encode_messages(norm_messages, thinking_mode=mode, reasoning_effort=effort)
            if _encode_tokenize_prompt is not None:
                ids = _encode_tokenize_prompt(prompt, types.SimpleNamespace(backend_tokenizer=TOKENIZER))
            else:
                ids = TOKENIZER.encode(prompt, add_special_tokens=False).ids
    except ValueError:
        raise
    except (AssertionError, TypeError, UnicodeError, OSError) as exc:
        raise ValueError(f"Failed to encode message content: {exc}") from exc
    if len(ids) + budget > CONTEXT:
        raise ValueError(f"Prompt plus reserved output exceeds context limit of {CONTEXT} tokens")
    return ids, budget, mode, vl_payload


def complete(ids, budget, mode, meter_key, stream=None, vl_payload=None):
    global active_meter
    cur_model = active_model_id()
    request_id = uuid.uuid4().hex
    progress = ENGINE / "outbox" / (request_id + ".progress")
    active_meter = (meter_key, progress)
    job = {"id": request_id, "kind": "decode", "start": {"prompt_ids": ids}, "budget": budget}
    vl_file = None
    if vl_payload is not None:
        import torch
        vl_file = ENGINE / "inbox" / (request_id + ".vl.pt")
        torch.save(vl_payload, vl_file)
        job["vl_path"] = str(vl_file)
    pending = ENGINE / "inbox" / (request_id + ".tmp")
    result = ENGINE / "outbox" / (request_id + ".json")
    reader = None
    disconnected = False
    try:
        if stream:
            stream.start(cur_model, len(ids), "msg_" + request_id)
            progress.with_suffix(".stream").touch()
            reader = progress.with_suffix(".chunks").open("x+b")
        pending.write_text(json.dumps(job))
        pending.rename(pending.with_suffix(".json"))
        deadline = time.monotonic() + 600
        last_update = None
        while True:
            finished = result.is_file()
            if reader and not disconnected:
                while True:
                    offset = reader.tell()
                    line = reader.readline()
                    if not line.endswith(b"\n"):
                        reader.seek(offset)
                        break
                    batch = json.loads(line)
                    try:
                        stream.batch(batch["ids"], batch["metrics"])
                    except (BrokenPipeError, ConnectionResetError):
                        progress.with_suffix(".cancel").touch()
                        disconnected = True
                        break
            if finished:
                break
            try:
                updated = progress.stat().st_mtime_ns
            except FileNotFoundError:
                updated = None
            if updated != last_update:
                deadline, last_update = time.monotonic() + 600, updated
            if (ENGINE / "STOPPED").exists() or time.monotonic() >= deadline:
                raise TimeoutError("Engine did not complete the request within the timeout")
            time.sleep(0.002 if reader else 0.005)
        if disconnected:
            raise ConnectionAbortedError()
        data = json.loads(result.read_bytes())
        if data["error"]:
            raise RuntimeError(data["error"])
        rank = data["ranks"][0]
        tokens = rank["graph"]["output_ids"]
        reason = "length"
        if EOS in tokens:
            tokens = tokens[:tokens.index(EOS) + 1]
            reason = "stop"
        elif len(tokens) != budget:
            raise RuntimeError("Incomplete engine output")
        visible = tokens[:-1] if reason == "stop" else tokens
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                 "total_tokens": len(ids) + len(tokens)}
        reasoning_content = None
        tool_calls = None
        parse_valid = None
        if mode == "thinking":
            end = visible.index(END_THINK) if END_THINK in visible else len(visible)
            usage["completion_tokens_details"] = {"reasoning_tokens": end}
            reasoning_ids = visible[:end]
            visible = visible[end + 1:]
            if not isinstance(stream, MessageStream):
                reasoning_content = TOKENIZER.decode(reasoning_ids, skip_special_tokens=True)
        content = TOKENIZER.decode(visible, skip_special_tokens=True)
        if not isinstance(stream, MessageStream) and _parse_completion_text is not None and reason == "stop":
            raw_text = TOKENIZER.decode(tokens, skip_special_tokens=False)
            try:
                parsed = _parse_completion_text(raw_text, mode)
                content = parsed.get("content", content)
                if mode == "thinking" or parsed.get("reasoning_content"):
                    reasoning_content = parsed.get("reasoning_content", "")
                if parsed.get("tool_calls"):
                    tool_calls = parsed["tool_calls"]
                    reason = "tool_calls"
                parse_valid = True
            except Exception:
                parse_valid = False
        message = {"role": "assistant", "content": content}
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content
        if tool_calls:
            message["tool_calls"] = tool_calls
        metrics = dict(rank["metrics"])
        pc = metrics.get("prefix_cache")
        if isinstance(pc, dict) and "cached_prompt_tokens" in pc:
            usage["prompt_tokens_details"] = {"cached_tokens": pc["cached_prompt_tokens"]}
        if parse_valid is not None:
            metrics["encoding_parse_valid"] = parse_valid
        return {"id": "chatcmpl-" + request_id, "created": int(time.time()), "object": "chat.completion",
                "model": cur_model, "choices": [{"index": 0, "message": message,
                                             "finish_reason": reason}],
                "usage": usage, "metrics": metrics}
    finally:
        if reader:
            reader.close()
        for path in result.parent.glob(request_id + ".*"):
            path.unlink(missing_ok=True)
        pending.with_suffix(".taken").unlink(missing_ok=True)
        if vl_file is not None:
            vl_file.unlink(missing_ok=True)


def flush_cache(timeout_s: float = 30.0):
    request_id = uuid.uuid4().hex
    job = {"id": request_id, "kind": "flush_cache"}
    pending = ENGINE / "inbox" / (request_id + ".tmp")
    result = ENGINE / "outbox" / (request_id + ".json")
    try:
        pending.write_text(json.dumps(job))
        pending.rename(pending.with_suffix(".json"))
        deadline = time.monotonic() + timeout_s
        while not result.is_file():
            if (ENGINE / "STOPPED").exists() or time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for prefix cache flush")
            time.sleep(0.005)
        data = json.loads(result.read_bytes())
        if data.get("error"):
            raise RuntimeError(data["error"])
        return {"status": "ok", "flushed": True}
    finally:
        for path in result.parent.glob(request_id + ".*"):
            path.unlink(missing_ok=True)
        pending.with_suffix(".taken").unlink(missing_ok=True)


def switch_runtime(artifact: str, timeout_s: float = 900.0):
    request_id = uuid.uuid4().hex
    job = {"id": request_id, "kind": "switch", "artifact": artifact}
    pending = ENGINE / "inbox" / (request_id + ".tmp")
    result = ENGINE / "outbox" / (request_id + ".json")
    try:
        pending.write_text(json.dumps(job))
        pending.rename(pending.with_suffix(".json"))
        deadline = time.monotonic() + timeout_s
        while not result.is_file():
            if (ENGINE / "STOPPED").exists() or time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for runtime hot-swap")
            time.sleep(0.01)
        data = json.loads(result.read_bytes())
        if data.get("error"):
            raise RuntimeError(data["error"])
        rank0 = data["ranks"][0]
        return {
            "status": "ok",
            "active": rank0["active"],
            "switch_history": rank0.get("switch_history", []),
            "warning": (
                "In-process Option A hot-swap shares one CUDA context across artifacts. "
                "Use isolated containers (serve_demo.sh) for official timing."
            ),
        }
    finally:
        for path in result.parent.glob(request_id + ".*"):
            path.unlink(missing_ok=True)
        pending.with_suffix(".taken").unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, data, mime="application/json"):
        raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def error(self, status, text):
        self.send_body(status, {"error": {"message": text, "type": "invalid_request_error" if status < 500
                                         else "server_error", "param": None, "code": None}})

    def do_GET(self):
        cur_model = active_model_id()
        if self.path in ("/", "/index.html"):
            raw = (NATIVE / "index.html").read_text().replace("__LOCAL_MODEL__", cur_model).replace("__OUTPUT_LIMIT__", str(MAX_OUTPUT))
            self.send_body(200, raw.encode(), "text/html")
        elif self.path in ASSETS:
            asset = ASSETS[self.path]
            self.send_body(200, asset.read_bytes(), mimetypes.guess_type(asset.name)[0] or "application/octet-stream")
        elif self.path == "/health":
            state = read_active_state()
            locked = is_runtime_locked(state)
            self.send_body(200, dict(
                status="ok",
                queued=0,
                slot="BUSY" if SLOT.locked() else "IDLE",
                hotswap_enabled=state.get("hotswap_enabled", HOTSWAP_ENABLED),
                runtime_locked=locked,
                vision_enabled=VISION_CFG is not None,
                multimodal_enabled=VISION_CFG is not None,
                active_artifact=state["active"].get("slug"),
                active_model=cur_model,
            ))
        elif self.path == "/v1/runtimes":
            state = dict(read_active_state())
            locked = is_runtime_locked(state)
            state["runtime_locked"] = locked
            if locked and state.get("active") and state.get("available_artifacts"):
                active_slug = state["active"].get("slug")
                filtered = [a for a in state["available_artifacts"] if a.get("slug") == active_slug]
                if filtered:
                    state["available_artifacts"] = filtered
            self.send_body(200, state)
        elif self.path == "/v1/runtime/switch/progress":
            prog_file = ENGINE / "SWITCH_PROGRESS.json"
            if prog_file.is_file():
                try:
                    return self.send_body(200, json.loads(prog_file.read_text(encoding="utf-8")))
                except Exception:
                    pass
            self.send_body(200, {"active": False, "stage": "idle", "percent": 0, "detail": ""})
        elif self.path == "/naivert/examples.json":
            self.send_body(200, (STUDIO / "examples.json").read_bytes())
        elif self.path == "/v1/models":
            state = read_active_state()
            self.send_body(200, {"object": "list", "data": [{"id": cur_model, "object": "model",
                          "created": CREATED, "owned_by": "local", "runtime_commit": active_commit(),
                          "artifact_slug": state["active"].get("slug"),
                          "hotswap_enabled": state.get("hotswap_enabled", HOTSWAP_ENABLED),
                          "vision_enabled": VISION_CFG is not None,
                          "multimodal_enabled": VISION_CFG is not None,
                          "max_output_tokens": MAX_OUTPUT,
                          "context_length": CONTEXT}]})
        else:
            self.error(404, "Unknown path")

    def do_POST(self):
        if self.path == "/v1/cache/flush":
            if not SLOT.acquire(blocking=False):
                return self.error(429, "Engine is busy with another request; please retry shortly")
            try:
                self.send_body(200, flush_cache())
            except TimeoutError as exc:
                self.error(504, str(exc))
            except Exception as exc:
                logging.exception("Cache flush failed")
                self.error(500, f"Cache flush failed: {exc}")
            finally:
                SLOT.release()
            return
        if self.path == "/v1/runtime/switch":
            if not (HOTSWAP_ENABLED or (ENGINE / "ACTIVE.json").is_file()):
                return self.error(404, "Hot-swap mode is not enabled on this server (start with serve_hotswap.sh)")
            if is_runtime_locked():
                return self.error(403, f"Runtime switching is locked to the active artifact ({read_active_state()['active'].get('slug')})")
            if self.headers.get_content_type() != "application/json":
                return self.error(415, "Content-Type must be application/json")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    return self.error(413, "Request body must be between 1 and 8192 bytes")
                body = json.loads(self.rfile.read(length))
                artifact = body.get("artifact")
                if not isinstance(artifact, str) or not artifact.strip():
                    raise ValueError("Provide a non-empty string field 'artifact' (slug or commit prefix)")
            except (ValueError, RecursionError) as exc:
                return self.error(400, str(exc))
            if not SLOT.acquire(blocking=False):
                return self.error(429, "Engine is busy with another request; please retry shortly")
            try:
                resp = switch_runtime(artifact.strip())
                self.send_body(200, resp)
            except TimeoutError as exc:
                self.error(504, str(exc))
            except Exception as exc:
                logging.exception("Runtime switch failed")
                self.error(500, f"Runtime switch failed: {exc}")
            finally:
                SLOT.release()
            return
        if self.path not in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            return self.error(404, "Unknown path")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 24 * 1024 * 1024:
                return self.error(413, "Request body must be between 1 and 25165824 bytes")
            body = json.loads(self.rfile.read(length))
            native = self.path == "/v1/messages"
            is_responses = self.path == "/v1/responses"
            if native:
                req_body = chat_request(body)
                want_stream = True
            elif is_responses:
                req_body, want_stream = responses_to_chat_request(body)
            else:
                req_body = body
                want_stream = bool(body.get("stream", False)) if isinstance(body, dict) else False
            ids, budget, mode, vl_payload = parse_request(req_body)
        except (ValueError, RecursionError) as exc:
            return self.error(400, str(exc))
        if not SLOT.acquire(blocking=False):
            return self.error(429, "Engine is busy with another request; please retry shortly")
        has_tools = bool(req_body.get("tools")) if isinstance(req_body, dict) else False
        if native:
            stream = MessageStream(self, TOKENIZER, EOS, END_THINK, mode)
        elif is_responses and want_stream:
            stream = ResponseStream(self, TOKENIZER, EOS, END_THINK, mode, has_tools=has_tools)
        elif want_stream:
            stream = ChatCompletionStream(self, TOKENIZER, EOS, END_THINK, mode, has_tools=has_tools)
        else:
            stream = None
        try:
            response = complete(ids, budget, mode, self.headers.get("X-Demo-Meter", ""), stream, vl_payload=vl_payload)
            if stream:
                stream.finish(response)
            elif is_responses:
                self.send_body(200, chat_result_to_response(response))
            else:
                self.send_body(200, response)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            logging.exception("Engine request failed")
            message = "Engine decode failed; see server logs for details"
            if stream:
                try:
                    if hasattr(stream, "error"):
                        stream.error(message)
                    else:
                        stream.event("error", error=dict(type="api_error", message=message))
                except OSError:
                    pass
            else:
                self.error(504 if isinstance(exc, TimeoutError) else 500, message)
        finally:
            global active_meter
            active_meter = None
            SLOT.release()


if __name__ == "__main__":
    host = os.environ.get("STUDIO_HOST", "127.0.0.1")
    port = int(os.environ.get("STUDIO_PORT", "18843"))
    with ThreadingHTTPServer((host, port), Handler) as http:
        print(f"Demo ready: http://{host}:{port}/", flush=True)
        http.serve_forever()
