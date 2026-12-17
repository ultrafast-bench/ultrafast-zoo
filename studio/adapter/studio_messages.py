"""Ultrafast-Bench Studio's Messages transport for the DeepSeek-V4.1-Flash demo."""
import json


def chat_request(body):
    if not isinstance(body, dict) or body.get("stream") is not True:
        raise ValueError("Studio Messages requires stream=true")
    mode = body.get("thinking", {"type": "disabled"})
    if not isinstance(mode, dict) or mode.get("type") not in ("enabled", "disabled"):
        raise ValueError("Invalid thinking mode")
    messages = []
    if "system" in body:
        messages.append({"role": "system", "content": body["system"]})
    if not isinstance(body.get("messages"), list):
        raise ValueError("Expected text messages")
    for message in body["messages"]:
        if not isinstance(message, dict) or message.get("role") not in ("assistant", "user"):
            raise ValueError("Expected an assistant or user message")
        content = message.get("content")
        if isinstance(content, list):
            has_image = False
            norm_blocks = []
            for b in content:
                if not isinstance(b, dict):
                    raise ValueError("Content blocks must be JSON objects")
                btype = b.get("type")
                if btype == "text" and isinstance(b.get("text"), str):
                    norm_blocks.append({"type": "text", "text": b["text"]})
                elif btype == "image" and message["role"] == "user":
                    src = b.get("source")
                    if not isinstance(src, dict) or not (src.get("data") or src.get("url")):
                        raise ValueError("Image block requires source.data (base64) or source.url")
                    has_image = True
                    norm_blocks.append({"type": "image", "source": src})
                elif btype == "image_url" and message["role"] == "user":
                    iu = b.get("image_url")
                    url = iu if isinstance(iu, str) else (iu.get("url") if isinstance(iu, dict) else None)
                    if not isinstance(url, str) or not url:
                        raise ValueError("image_url block requires a non-empty url")
                    has_image = True
                    norm_blocks.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    raise ValueError(f"Unsupported content block type '{btype}' for role '{message['role']}'")
            content = norm_blocks if has_image else "".join(b["text"] for b in norm_blocks)
        messages.append({"role": message["role"], "content": content})
    return {"model": body.get("model"), "max_tokens": body.get("max_tokens"), "messages": messages,
            "thinking_mode": "thinking" if mode["type"] == "enabled" else "chat"}


class MessageStream:
    def __init__(self, handler, tokenizer, eos, end_think, mode):
        from tokenizers.decoders import DecodeStream
        self.handler = handler
        self.tokenizer, self.eos, self.end_think = tokenizer, eos, end_think
        self.thinking = mode == "thinking"
        self.reasoning_tokens = 0
        self.decoder = DecodeStream(skip_special_tokens=True)
        self.emitted = ""

    def event(self, kind, **data):
        payload = json.dumps({"type": kind, **data}, ensure_ascii=False)
        self.handler.wfile.write(f"event: {kind}\ndata: {payload}\n\n".encode())
        self.handler.wfile.flush()

    def start(self, model, prompt_count, request_id):
        self.handler.send_response(200)
        self.handler.send_header("Content-Type", "text/event-stream")
        self.handler.send_header("Cache-Control", "no-store")
        self.handler.send_header("X-Accel-Buffering", "no")
        self.handler.end_headers()
        self.event("message_start", message=dict(id=request_id, type="message", role="assistant", model=model,
                   content=[], stop_reason=None, usage=dict(input_tokens=prompt_count, output_tokens=0)))
        self.event("content_block_start", index=0, content_block=dict(type="text", text=""))

    def batch(self, ids, metrics):
        pieces = []
        for token in ids:
            if token == self.eos:
                break
            if self.thinking:
                if token == self.end_think:
                    self.thinking = False
                else:
                    self.reasoning_tokens += 1
                continue
            piece = self.decoder.step(self.tokenizer, token)
            if piece:
                pieces.append(piece)
        text = "".join(pieces)
        meta = dict(generated_tokens=metrics["tokens"], metrics=dict(metrics, reasoning_tokens=self.reasoning_tokens),
                    thinking=self.thinking)
        if text:
            self.emitted += text
            self.event("content_block_delta", index=0, delta=dict(type="text_delta", text=text), naivert=meta)
        else:
            self.event("ping", naivert=meta)

    def finish(self, result):
        choice = result["choices"][0]
        full = choice["message"]["content"]
        if not full.startswith(self.emitted):
            raise RuntimeError("Incremental and final text disagree")
        rest = full[len(self.emitted):]
        metrics, usage = result["metrics"], result["usage"]
        if rest:
            self.event("content_block_delta", index=0, delta=dict(type="text_delta", text=rest),
                       naivert=dict(generated_tokens=metrics["tokens"]))
        self.event("content_block_stop", index=0)
        timings = dict(metrics, predicted_per_second=metrics["decode_tps"], prompt_ms=1000*metrics["prefill_seconds"],
                       reasoning_tokens=usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0))
        self.event("message_delta", delta=dict(stop_reason="end_turn" if choice["finish_reason"] == "stop"
                                               else "max_tokens", stop_sequence=None),
                   usage=dict(output_tokens=usage["completion_tokens"]), naivert=dict(timings=timings))
        self.event("message_stop")
