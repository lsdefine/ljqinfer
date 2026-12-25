"""Service layer for the ljqinfer stack.

Strict layering: talks to the strategy layer through exactly one entry point,
``strategy.query(input_ids, max_new_tokens) -> Queue``.  Never imports torch,
the model layer, or any kernel module.

Stages: intake -> template -> tokenize -> decode/parse.
"""

from __future__ import annotations

import json
import re
import os
import time
import uuid
from dataclasses import dataclass, field
from queue import Queue
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from jinja2 import Environment
from tokenizers import Tokenizer
from strategy.sampling_config import sampling_config, DEFAULT_TEMPERATURE
from strategy.thinking_budget import validate_budget

__all__ = ["ServiceLayer", "ServiceError", "GenerationResult", "SurfaceParser"]

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TOKENIZER = os.environ.get('GLM53_WEIGHTS', '/path/to/glm53_weights') + '/tokenizer.json'
DEFAULT_TEMPLATE = os.path.join(HERE, "chat_template.jinja")

# Surface tokens of GLM-5.2, confirmed against GGUF metadata + tokenizer.
TOKEN_EOS = 154820          # <|endoftext|>
TOKEN_USER = 154827         # <|user|>        -> turn finished
TOKEN_ASSISTANT = 154828    # <|assistant|>
TOKEN_OBSERVATION = 154829  # <|observation|> -> model wants a tool result

STOP_IDS = {TOKEN_EOS, TOKEN_USER, TOKEN_OBSERVATION}
DEFAULT_MAX_TOKENS = 16384

# GLM-5.3's shipped template defaults to Max and always opens <think>.
# API effort labels must not be silently reinterpreted as another level.
DEFAULT_REASONING_EFFORT = "max"
REASONING_EFFORTS = {"low", "high", "max"}


class ServiceError(Exception):
    """Malformed request or failed generation."""


@dataclass
class GenerationResult:
    message_id: str
    model: str
    content: List[Dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0
    stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Anthropic ``message`` object as returned by /v1/messages."""
        return {
            "id": self.message_id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": self.content,
            "stop_reason": self.stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": self.input_tokens,
                      "output_tokens": self.output_tokens},
            "ljqinfer": self.stats,
        }


_TOOL_CALL_RE = re.compile(
    r"<tool_call>(?P<name>.*?)(?P<body>(?:<arg_key>.*?</arg_key>"
    r"<arg_value>.*?</arg_value>)*)</tool_call>", re.DOTALL)
_ARG_RE = re.compile(
    r"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>",
    re.DOTALL)

_TAGS = ("</think>", "<tool_call>", "</tool_call>", "<think>")
_MAX_TAG = max(len(t) for t in _TAGS)


def _coerce(raw: str) -> Any:
    """Argument values are JSON when not plain strings; recover that."""
    text = raw.strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return raw


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Extract ``<tool_call>`` blocks into Anthropic ``tool_use`` blocks."""
    calls: List[Dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        arguments = {
            arg.group("key").strip(): _coerce(arg.group("value"))
            for arg in _ARG_RE.finditer(match.group("body"))
        }
        calls.append({
            "type": "tool_use",
            "id": "toolu_" + uuid.uuid4().hex[:24],
            "name": match.group("name").strip(),
            "input": arguments,
        })
    return calls


class SurfaceParser:
    """Split the raw model stream into thinking / text / tool-call segments.

    The prompt ends with an opening think tag, so generation starts inside the
    reasoning block.  Text is released only once it can no longer be the start
    of a control tag, which keeps deltas free of markup.
    """

    THINKING = "thinking"
    TEXT = "text"
    TOOL = "tool"

    def __init__(self, thinking: bool = True) -> None:
        self.state = self.THINKING if thinking else self.TEXT
        self._buf = ""
        self.tool_source = ""

    def feed(self, chunk: str) -> List[Tuple[str, str]]:
        self._buf += chunk
        return self._drain(final=False)

    def flush(self) -> List[Tuple[str, str]]:
        return self._drain(final=True)

    def _drain(self, final: bool) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        while True:
            if self.state == self.THINKING:
                head, sep, tail = self._buf.partition("</think>")
                if sep:
                    if head:
                        out.append((self.THINKING, head))
                    self._buf, self.state = tail, self.TEXT
                    continue
                safe = self._safe_split(final)
                if safe:
                    out.append((self.THINKING, safe))
                return out

            if self.state == self.TEXT:
                head, sep, tail = self._buf.partition("<tool_call>")
                if sep:
                    if head:
                        out.append((self.TEXT, head))
                    self.tool_source += "<tool_call>"
                    self._buf, self.state = tail, self.TOOL
                    continue
                safe = self._safe_split(final)
                if safe:
                    out.append((self.TEXT, safe))
                return out

            # TOOL: accumulate verbatim, never stream to the client.
            head, sep, tail = self._buf.partition("</tool_call>")
            if sep:
                self.tool_source += head + "</tool_call>"
                self._buf, self.state = tail, self.TEXT
                continue
            if final:
                self.tool_source += self._buf
                self._buf = ""
            return out

    def _safe_split(self, final: bool) -> str:
        """Emit buffered text minus a possible partial tag at the tail."""
        if final:
            text, self._buf = self._buf, ""
            return text
        keep = 0
        for size in range(min(_MAX_TAG, len(self._buf)), 0, -1):
            tail = self._buf[-size:]
            if any(tag.startswith(tail) for tag in _TAGS):
                keep = size
                break
        if keep == 0:
            text, self._buf = self._buf, ""
            return text
        text, self._buf = self._buf[:-keep], self._buf[-keep:]
        return text


class ServiceLayer:
    """Turns Anthropic-style requests into strategy-layer generations."""

    def __init__(self, strategy: Any,
                 tokenizer_path: str = DEFAULT_TOKENIZER,
                 template_path: str = DEFAULT_TEMPLATE,
                 model_name: str = "ljqinfer-glm-5.2",
                 max_output_tokens: int = DEFAULT_MAX_TOKENS,
                 max_total_tokens: int = 68 * 1024) -> None:
        if strategy is None or not hasattr(strategy, "query"):
            raise ServiceError("strategy must expose .query(input_ids, ...)")
        self._strategy = strategy
        self.model_name = model_name
        self.max_output_tokens = int(max_output_tokens)
        self.max_total_tokens = int(max_total_tokens)
        if self.max_total_tokens <= 0:
            raise ServiceError("max_total_tokens must be positive")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        with open(template_path, "r", encoding="utf-8") as handle:
            source = handle.read()
        env = Environment(extensions=["jinja2.ext.loopcontrols"], trim_blocks=False, lstrip_blocks=False)
        env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
        # HF chat templates call ``tojson(ensure_ascii=False, indent=..)``,
        # which plain jinja2's filter does not accept.
        def _tojson(value, indent=None, ensure_ascii=False, **_kw):
            return json.dumps(value, indent=indent, ensure_ascii=ensure_ascii)
        env.filters["tojson"] = _tojson
        self._template = env.from_string(source)

    # -- stage 1: intake ---------------------------------------------------

    @staticmethod
    def _flatten(content: Any) -> str:
        """Anthropic content blocks -> plain text."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)

    @staticmethod
    def _normalise_tools(tools: Any) -> Optional[List[Dict[str, Any]]]:
        """Anthropic uses ``input_schema``; the template wants ``parameters``."""
        if not tools:
            return None
        out: List[Dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if "function" in tool:
                tool = tool["function"]
            entry = {"name": tool.get("name"),
                     "description": tool.get("description", "")}
            schema = tool.get("input_schema") or tool.get("parameters")
            if schema:
                entry["parameters"] = schema
            out.append(entry)
        return out or None

    @staticmethod
    def _reasoning(message: Dict[str, Any]) -> str:
        """Recover an assistant turn's reasoning text for the template.

        Accepts Anthropic ``thinking``/``redacted_thinking`` content blocks as
        well as the OpenAI-style ``reasoning_content`` field.  Inline
        ``<think>..</think>`` text is left alone: the template splits it.
        """
        explicit = message.get("reasoning_content")
        if isinstance(explicit, str) and explicit.strip():
            return explicit
        content = message.get("content")
        if not isinstance(content, list):
            return ""
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "thinking":
                parts.append(item.get("thinking") or "")
            elif item.get("type") == "redacted_thinking":
                parts.append(item.get("data") or "")
        return "".join(parts)

    @staticmethod
    def _thinking_options(request: Dict[str, Any],
                          max_tokens: int) -> Dict[str, Any]:
        """Resolve wire controls against the shipped GLM-5.3 capabilities.

        Anthropic output_config.effort and OpenAI reasoning_effort share one
        native contract. Extensions may express the same value, never override
        a contradictory value. This model template has no no-thinking mode or
        hard per-thinking token budget. budget_tokens enables the DSV41F soft
        end-token bias, not a hard truncation or a no-thinking mode.
        """
        efforts = []
        for name in ("reasoning_effort",):
            if request.get(name) is not None:
                efforts.append((name, request[name]))
        containers = {}
        for name in ("reasoning", "output_config", "chat_template_kwargs"):
            value = request.get(name)
            if value is not None and not isinstance(value, dict):
                raise ServiceError(f"'{name}' must be an object")
            containers[name] = value or {}
        for name, key in (("reasoning", "effort"),
                          ("output_config", "effort"),
                          ("chat_template_kwargs", "reasoning_effort")):
            value = containers[name].get(key)
            if value is not None:
                efforts.append((f"{name}.{key}", value))

        budgets = []
        if "thinking_budget_tokens" in request:
            budgets.append(request["thinking_budget_tokens"])
        thinking = request.get("thinking")
        if thinking is not None:
            if not isinstance(thinking, dict):
                raise ServiceError("'thinking' must be an object")
            kind = thinking.get("type")
            if not isinstance(kind, str) or kind not in {"enabled", "adaptive", "disabled"}:
                raise ServiceError("'thinking.type' must be 'enabled', 'adaptive' or 'disabled'")
            if kind == "disabled":
                raise ServiceError("GLM-5.3's native template does not support disabled thinking; use low effort")
            if "budget_tokens" in thinking:
                budgets.append(thinking["budget_tokens"])

        try:
            budgets = [validate_budget(value) for value in budgets]
        except ValueError as exc:
            raise ServiceError(str(exc)) from exc
        if len(set(budgets)) > 1:
            raise ServiceError("conflicting thinking budget controls")
        budget = budgets[0] if budgets else max_tokens * 8 // 10

        for name, value in (("enable_thinking", request.get("enable_thinking")),
                            ("chat_template_kwargs.enable_thinking",
                             containers["chat_template_kwargs"].get("enable_thinking"))):
            if value is not None:
                if not isinstance(value, bool):
                    raise ServiceError(f"'{name}' must be a boolean")
                if not value:
                    raise ServiceError("GLM-5.3's native template does not support disabled thinking; use low effort")

        for name, value in efforts:
            if not isinstance(value, str) or value not in REASONING_EFFORTS:
                raise ServiceError(f"'{name}' is unsupported by GLM-5.3; supported efforts: low, high, max")
        if len({value for _, value in efforts}) > 1:
            raise ServiceError("conflicting reasoning effort controls")
        effort = efforts[0][1] if efforts else DEFAULT_REASONING_EFFORT
        clears = [value for value in
                  (request.get("clear_thinking"), containers["chat_template_kwargs"].get("clear_thinking"))
                  if value is not None]
        if any(not isinstance(value, bool) for value in clears):
            raise ServiceError("'clear_thinking' must be a boolean")
        if len(set(clears)) > 1:
            raise ServiceError("conflicting clear_thinking controls")
        return {"enable_thinking": True, "reasoning_effort": effort,
                "clear_thinking": clears[0] if clears else True,
                "thinking_budget_tokens": budget}

    def intake(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and normalise a ``/v1/messages`` payload."""
        if not isinstance(request, dict):
            raise ServiceError("request body must be a JSON object")
        raw_messages = request.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ServiceError("'messages' must be a non-empty array")

        messages: List[Dict[str, Any]] = []
        system = request.get("system")
        if system:
            messages.append({"role": "system",
                             "content": self._flatten(system)})

        for entry in raw_messages:
            if not isinstance(entry, dict):
                raise ServiceError("each message must be an object")
            role, content = entry.get("role"), entry.get("content")
            if role not in ("user", "assistant"):
                raise ServiceError(f"unsupported message role: {role!r}")

            # A user turn carrying tool_result blocks is really a tool turn.
            if role == "user" and isinstance(content, list):
                results = [b for b in content if isinstance(b, dict)
                           and b.get("type") == "tool_result"]
                if results:
                    for block in results:
                        messages.append({
                            "role": "tool",
                            "content": self._flatten(block.get("content"))})
                    leftover = self._flatten(content)
                    if leftover.strip():
                        messages.append({"role": "user", "content": leftover})
                    continue

            if role == "assistant":
                turn: Dict[str, Any] = {"role": "assistant",
                                        "content": self._flatten(content)}
                # Keep the turn's own chain of thought: the template replays it
                # verbatim for the current turn (and for every turn when
                # clear_thinking is false), which is what tool-call loops need.
                reasoning = self._reasoning(entry)
                if reasoning.strip():
                    turn["reasoning_content"] = reasoning
                if isinstance(content, list):
                    uses = [b for b in content if isinstance(b, dict)
                            and b.get("type") == "tool_use"]
                    if uses:
                        turn["tool_calls"] = [
                            {"name": u.get("name"),
                             "arguments": u.get("input") or {}} for u in uses]
                messages.append(turn)
                continue

            messages.append({"role": role, "content": self._flatten(content)})

        try:
            max_tokens = request.get("max_tokens")
            max_tokens = DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
                raise ValueError("not an integer")
        except (TypeError, ValueError):
            raise ServiceError("'max_tokens' must be an integer")
        if max_tokens <= 0:
            raise ServiceError("'max_tokens' must be positive")

        max_tokens = min(max_tokens, self.max_output_tokens)
        thinking = self._thinking_options(request, max_tokens)

        plan = {"messages": messages,
                "tools": self._normalise_tools(request.get("tools")),
                "max_tokens": max_tokens,
                "model": request.get("model") or self.model_name}
        try:
            plan["sampling"] = sampling_config(
                temperature=request.get("temperature", DEFAULT_TEMPERATURE),
                top_p=request.get("top_p", .95), seed=request.get("seed"),
                thinking_budget_tokens=thinking["thinking_budget_tokens"])
        except ValueError as exc:
            raise ServiceError(str(exc)) from exc
        plan.update(thinking)
        return plan

    # -- stage 2 + 3: template and tokenizer -------------------------------

    def render(self, plan: Dict[str, Any]) -> str:
        return self._template.render(
            messages=plan["messages"],
            tools=plan["tools"],
            add_generation_prompt=True,
            reasoning_effort=plan.get("reasoning_effort"),
            clear_thinking=plan.get("clear_thinking", True))

    def encode(self, prompt: str) -> List[int]:
        return self.tokenizer.encode(prompt, add_special_tokens=False).ids

    def build(self, request: Dict[str, Any]) -> Tuple[List[int], Dict[str, Any]]:
        plan = self.intake(request)
        input_ids = self.encode(self.render(plan))
        total_tokens = len(input_ids) + plan["max_tokens"]
        if total_tokens > self.max_total_tokens:
            raise ServiceError(
                f"input tokens ({len(input_ids)}) + max output tokens "
                f"({plan['max_tokens']}) = {total_tokens} exceeds "
                f"--max-total-tokens ({self.max_total_tokens})")
        return input_ids, plan

    # -- stage 4: strategy hand-off ----------------------------------------

    def _consume(self, queue: Queue,
                 counter: Optional[List[int]] = None,
                 ) -> Iterator[Tuple[List[int], bool]]:
        """Consume explicit strategy dict events; prefill is metadata only."""
        while True:
            event = queue.get()
            kind = event.get("type")
            if kind == "error":
                raise ServiceError(f"generation failed: {event.get('error')}")
            if kind == "prefill":
                continue
            if kind == "token":
                ids = event.get("token_ids") or []
                kept: List[int] = []
                for token in ids:
                    if token in STOP_IDS:
                        queue.finish_reason = "eos"
                        if counter is not None:
                            counter[0] += len(kept) + 1
                        handle = getattr(queue, "cancel_handle", None)
                        if handle is not None:
                            handle.stop_at_semantic_eos()
                        yield kept, True
                        while True:
                            terminal = queue.get()
                            terminal_kind = terminal.get("type")
                            if terminal_kind == "error":
                                raise ServiceError(
                                    f"generation failed: {terminal.get('error')}")
                            if terminal_kind == "end":
                                return
                    kept.append(token)
                if counter is not None:
                    counter[0] += len(kept)
                if kept:
                    yield kept, False
                continue
            if kind == "end":
                queue.finish_reason = event.get("finish_reason")
                yield [], True
                return
            raise ServiceError(f"unknown strategy event type: {kind!r}")

    @staticmethod
    def _stop_reason(queue: Queue, calls: List[Any]) -> str:
        # Engine termination is authoritative, even with completed tool calls.
        if getattr(queue, "finish_reason", None) in ("length", "max_tokens"):
            return "max_tokens"
        return "tool_use" if calls else "end_turn"

    def _decode_stream(self, queue: Queue,
                       counter: Optional[List[int]] = None,
                       ) -> Iterator[str]:
        """Incremental text, safe against multi-byte pieces being split."""
        pending: List[int] = []
        emitted = ""
        for ids, stopped in self._consume(queue, counter):
            if ids:
                pending.extend(ids)
                text = self.tokenizer.decode(pending, skip_special_tokens=False)
                if text.endswith("\ufffd"):
                    continue          # partial UTF-8, wait for more tokens
                if len(text) > len(emitted):
                    yield text[len(emitted):]
                    emitted = text
            if stopped:
                text = self.tokenizer.decode(pending, skip_special_tokens=False)
                if len(text) > len(emitted):
                    yield text[len(emitted):]
                # Resume _consume once more so it can drain the strategy's
                # terminal event.  Returning here would close the generator
                # while the handle is still running and misclassify a normal
                # EOS/tool completion as a client cancellation.
                continue

    # -- stage 5: observability -------------------------------------------

    @staticmethod
    def _stats(queue: Queue, submitted_at: float, first_token_at: Optional[float],
               finished_at: float, output_tokens: int) -> Dict[str, Any]:
        """Flatten strategy QueryMetrics plus service-side wall clock timings.

        The service layer stays ignorant of how the numbers were produced: it
        only copies whatever public fields the strategy chose to publish.
        """
        stats: Dict[str, Any] = {}
        metrics = getattr(queue, "metrics", None)
        for name in ("input_tokens", "cache_hit_tokens", "cache_hit_rate",
                     "prefill_tokens",
                     "cache_stored_blocks", "cache_evicted_blocks",
                     "cache_lookup_seconds", "cache_load_seconds",
                     "model_prefill_seconds", "cache_store_seconds",
                     "cache_store_enqueue_seconds", "cache_store_drain_seconds",
                     "submit_to_prefill_seconds", "strategy_seconds",
                     "effective_prefill_tps", "model_prefill_tps"):
            value = getattr(metrics, name, None)
            if value is not None:
                stats[name] = round(value, 6) if isinstance(value, float) else value
        decode_seconds = (finished_at - first_token_at) if first_token_at else 0.0
        stats.update({
            "output_tokens": output_tokens,
            "queue_wait_seconds": round(
                (first_token_at or finished_at) - submitted_at, 6),
            "time_to_first_token_seconds": round(
                (first_token_at or finished_at) - submitted_at, 6),
            "decode_seconds": round(decode_seconds, 6),
            "total_seconds": round(finished_at - submitted_at, 6),
            "decode_tps": round(output_tokens / decode_seconds, 3)
            if decode_seconds > 0 else 0.0})
        decode_stats = getattr(queue, "decode_stats", None)
        if decode_stats:
            stats.update(decode_stats)
            proposed = int(decode_stats.get("proposed_tokens") or 0)
            if proposed:
                stats["mtp_accept_rate"] = round(decode_stats.get("accepted_tokens", 0) / proposed, 6)
            steps = int(decode_stats.get("decode_steps") or 0)
            if steps > 0:
                stats["mtp_accepted_per_step"] = round(
                    decode_stats.get("accepted_tokens", 0) / steps, 3)
                stats["decode_tokens_per_step"] = round(
                    output_tokens / steps, 3)
        return stats

    # -- public API --------------------------------------------------------

    def generate(self, request: Dict[str, Any], *,
                 on_submit: Optional[Callable[[Any], None]] = None) -> GenerationResult:
        """Non-streaming ``/v1/messages`` generation."""
        input_ids, plan = self.build(request)
        submitted_at = time.perf_counter()
        queue = self._strategy.query(input_ids, plan["max_tokens"], **plan["sampling"])
        if on_submit is not None:
            on_submit(getattr(queue, "cancel_handle", None))
        print(f"[service] blocking id={queue.request_id} input={len(input_ids)} "
              f"max_new={plan['max_tokens']}", flush=True)

        parser = SurfaceParser(plan["enable_thinking"])
        thinking: List[str] = []
        text: List[str] = []
        counter = [0]
        first_token_at: Optional[float] = None
        for chunk in self._decode_stream(queue, counter):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            for kind, piece in parser.feed(chunk):
                (thinking if kind == SurfaceParser.THINKING else text).append(piece)
        for kind, piece in parser.flush():
            (thinking if kind == SurfaceParser.THINKING else text).append(piece)

        message_id = f"msg_{uuid.uuid4().hex[:24]}"
        content: List[Dict[str, Any]] = []
        joined_think = "".join(thinking).strip()
        if joined_think:
            content.append({"type": "thinking", "thinking": joined_think,
                            "signature": uuid.uuid4().hex[:24]})
        joined_text = "".join(text).strip()
        if joined_text:
            content.append({"type": "text", "text": joined_text})

        calls = parse_tool_calls(parser.tool_source)
        for call in calls:
            content.append({"type": "tool_use",
                            "id": f"toolu_{uuid.uuid4().hex[:24]}",
                            "name": call["name"],
                            "input": call["input"]})

        stats = self._stats(queue, submitted_at, first_token_at,
                            time.perf_counter(), counter[0])
        stats["reasoning_effort"] = plan.get("reasoning_effort") or "off"
        stats.update(plan["sampling"])
        print(f"[ljqinfer] id={queue.request_id} "
              f"metrics={json.dumps(stats, ensure_ascii=False, sort_keys=True)}",
              flush=True)
        return GenerationResult(
            message_id=message_id,
            model=plan["model"],
            content=content or [{"type": "text", "text": ""}],
            stop_reason=self._stop_reason(queue, calls),
            input_tokens=len(input_ids),
            output_tokens=counter[0],
            stats=stats)

    def stream(self, request: Dict[str, Any], *,
               on_submit: Optional[Callable[[Any], None]] = None,
               ) -> Iterator[Dict[str, Any]]:
        """Streaming generation as Anthropic SSE events (dicts, not wire text).

        Thinking and text are streamed live; tool_use blocks are only known
        once complete, so they are emitted at the end.  ``on_submit`` exposes
        only the cancellation handle to the HTTP transport, allowing a queued
        request to be abandoned while this generator is blocked on its queue.
        """
        input_ids, plan = self.build(request)
        message_id = f"msg_{uuid.uuid4().hex[:24]}"

        submitted_at = time.perf_counter()
        queue = self._strategy.query(input_ids, plan["max_tokens"], **plan["sampling"])
        if on_submit is not None:
            on_submit(getattr(queue, "cancel_handle", None))
        print(f"[service] stream id={queue.request_id} input={len(input_ids)} "
              f"max_new={plan['max_tokens']}", flush=True)

        # message_start is driven by the explicit prefill queue event.
        prefill_event = queue.get()
        prefill_kind = prefill_event.get("type")
        if prefill_kind == "error":
            raise ServiceError(
                f"generation failed: {prefill_event.get('error')}")
        if prefill_kind != "prefill":
            raise ServiceError(
                f"expected prefill event, got {prefill_kind!r}")
        start_stats = dict(prefill_event.get("metrics") or {})
        yield {"type": "message_start",
               "message": {"id": message_id, "type": "message",
                           "role": "assistant", "model": plan["model"],
                           "content": [],
                           "usage": {"input_tokens": len(input_ids),
                                     "output_tokens": 0}},
               "ljqinfer": start_stats}
        parser = SurfaceParser(plan["enable_thinking"])
        counter = [0]
        first_token_at: Optional[float] = None
        index = -1
        open_kind: Optional[str] = None

        def _close() -> Iterator[Dict[str, Any]]:
            if open_kind is not None:
                yield {"type": "content_block_stop", "index": index}

        def _emit(kind: str, piece: str) -> Iterator[Dict[str, Any]]:
            nonlocal index, open_kind
            if kind != open_kind:
                yield from _close()
                index += 1
                block = ({"type": "thinking", "thinking": "",
                          "signature": uuid.uuid4().hex[:24]}
                         if kind == SurfaceParser.THINKING
                         else {"type": "text", "text": ""})
                yield {"type": "content_block_start",
                       "index": index, "content_block": block}
                open_kind = kind
            delta = ({"type": "thinking_delta", "thinking": piece}
                     if kind == SurfaceParser.THINKING
                     else {"type": "text_delta", "text": piece})
            yield {"type": "content_block_delta",
                   "index": index, "delta": delta}

        try:
            for chunk in self._decode_stream(queue, counter):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                for kind, piece in parser.feed(chunk):
                    yield from _emit(kind, piece)
            for kind, piece in parser.flush():
                yield from _emit(kind, piece)
        except ServiceError as exc:
            yield {"type": "error",
                   "error": {"type": "api_error", "message": str(exc)}}
            return
        finally:
            handle = getattr(queue, "cancel_handle", None)
            if handle is not None and handle.state not in ("done", "cancelled"):
                print(f"[service] generator-close id={handle.request_id} "
                      f"state={handle.state}; cancelling", flush=True)
                handle.cancel()

        yield from _close()
        open_kind = None

        calls = parse_tool_calls(parser.tool_source)
        for call in calls:
            index += 1
            yield {"type": "content_block_start", "index": index,
                   "content_block": {"type": "tool_use",
                                     "id": f"toolu_{uuid.uuid4().hex[:24]}",
                                     "name": call["name"], "input": {}}}
            yield {"type": "content_block_delta", "index": index,
                   "delta": {"type": "input_json_delta",
                             "partial_json": json.dumps(call["input"],
                                                        ensure_ascii=False)}}
            yield {"type": "content_block_stop", "index": index}

        stats = self._stats(queue, submitted_at, first_token_at,
                            time.perf_counter(), counter[0])
        stats["reasoning_effort"] = plan.get("reasoning_effort") or "off"
        stats.update(plan["sampling"])
        print(f"[ljqinfer] id={queue.request_id} "
              f"metrics={json.dumps(stats, ensure_ascii=False, sort_keys=True)}",
              flush=True)
        yield {"type": "message_delta",
               "delta": {"stop_reason": self._stop_reason(queue, calls),
                         "stop_sequence": None},
               "usage": {"input_tokens": len(input_ids),
                         "output_tokens": counter[0]},
               "ljqinfer": stats}
        yield {"type": "message_stop"}