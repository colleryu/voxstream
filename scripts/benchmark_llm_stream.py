#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any

from openai import AsyncOpenAI

from voxstream.agent import SYSTEM_PROMPT, build_speech_tool
from voxstream.config import load_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure raw OpenAI streaming timings for the VoxStream "
            "speak_reply tool call without printing credentials."
        )
    )
    parser.add_argument("--text", default="你好，用一句话介绍一下你自己。")
    parser.add_argument("--name", default="llm-stream")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--show-fragments",
        action="store_true",
        help="Include argument fragment lengths and short previews.",
    )
    parser.add_argument(
        "--schema",
        choices=("current", "voice-first", "voice-first-required"),
        default="current",
        help="Choose the speak_reply property order for an A/B comparison.",
    )
    parser.add_argument(
        "--ordered-prompt",
        action="store_true",
        help="Instruct the model to emit voice and language before text.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        help="Override reasoning_effort for an A/B comparison.",
    )
    parser.add_argument(
        "--extra-body-json",
        help="JSON object merged into the OpenAI-compatible request body.",
    )
    parser.add_argument(
        "--tool-choice",
        choices=("auto", "required", "speak_reply"),
        default="auto",
        help="Compare automatic versus forced speak_reply tool choice.",
    )
    return parser.parse_args()


def build_tool(schema: str) -> dict[str, object]:
    tool = build_speech_tool()
    if schema in {"voice-first", "voice-first-required"}:
        parameters = tool["function"]["parameters"]
        properties = parameters["properties"]
        parameters["properties"] = {
            "voice": properties["voice"],
            "language": properties["language"],
            "text": properties["text"],
        }
        if schema == "voice-first-required":
            parameters["required"] = ["voice", "language", "text"]
    return tool


async def run_once(
    client: AsyncOpenAI,
    *,
    model: str,
    text: str,
    name: str,
    show_fragments: bool,
    schema: str,
    ordered_prompt: bool,
    reasoning_effort: str | None,
    extra_body: dict[str, Any] | None,
    tool_choice: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    response_returned_at: float | None = None
    first_chunk_at: float | None = None
    first_empty_chunk_keys: list[str] | None = None
    first_delta_keys: list[str] | None = None
    first_reasoning_at: float | None = None
    first_tool_delta_at: float | None = None
    function_name_complete_at: float | None = None
    first_argument_at: float | None = None
    last_argument_at: float | None = None
    stream_finished_at: float | None = None
    finish_reason: str | None = None
    name_parts: list[str] = []
    argument_parts: list[str] = []
    fragments: list[dict[str, Any]] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    delta_key_names: set[str] = set()
    empty_chunk_count = 0

    system_prompt = SYSTEM_PROMPT
    if ordered_prompt:
        system_prompt += (
            "\nWhen calling speak_reply, always emit JSON arguments in this exact "
            'order: "voice", "language", "text". Always include all three fields.'
        )

    request_options: dict[str, Any] = {}
    if reasoning_effort is not None:
        request_options["reasoning_effort"] = reasoning_effort
    if extra_body is not None:
        request_options["extra_body"] = extra_body
    resolved_tool_choice: str | dict[str, Any] = tool_choice
    if tool_choice == "speak_reply":
        resolved_tool_choice = {
            "type": "function",
            "function": {"name": "speak_reply"},
        }

    stream = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        tools=[build_tool(schema)],
        temperature=0.6,
        stream=True,
        tool_choice=resolved_tool_choice,
        **request_options,
    )
    response_returned_at = time.perf_counter()
    try:
        async for chunk in stream:
            now = time.perf_counter()
            if first_chunk_at is None:
                first_chunk_at = now
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            delta = choice.delta
            delta_dump = delta.model_dump(exclude_none=True)
            delta_key_names.update(delta_dump.keys())
            reasoning = delta_dump.get("reasoning_content")
            if reasoning is None:
                reasoning = delta_dump.get("reasoning")
            if reasoning:
                if first_reasoning_at is None:
                    first_reasoning_at = now
                reasoning_parts.append(str(reasoning))
            if delta.content:
                content_parts.append(delta.content)

            has_tool_delta = bool(delta.tool_calls)
            if not delta.content and not has_tool_delta and not reasoning:
                empty_chunk_count += 1
                if first_empty_chunk_keys is None:
                    first_empty_chunk_keys = sorted(delta_key_names)

            for tool_delta in delta.tool_calls or []:
                if first_tool_delta_at is None:
                    first_tool_delta_at = now
                    first_delta_keys = sorted(delta_key_names)
                function = tool_delta.function
                name_delta = function.name if function and function.name else ""
                argument_delta = (
                    function.arguments if function and function.arguments else ""
                )
                if name_delta:
                    name_parts.append(name_delta)
                    if (
                        function_name_complete_at is None
                        and "".join(name_parts) == "speak_reply"
                    ):
                        function_name_complete_at = now
                if argument_delta:
                    if first_argument_at is None:
                        first_argument_at = now
                    last_argument_at = now
                    argument_parts.append(argument_delta)
                if show_fragments:
                    fragments.append(
                        {
                            "at_ms": round((now - started) * 1000, 1),
                            "index": tool_delta.index,
                            "name": name_delta or None,
                            "arguments_length": len(argument_delta),
                            "arguments_preview": argument_delta[:80] or None,
                        }
                    )
    finally:
        await stream.close()
        stream_finished_at = time.perf_counter()

    def elapsed_ms(timestamp: float | None) -> float | None:
        if timestamp is None:
            return None
        return round((timestamp - started) * 1000, 1)

    raw_arguments = "".join(argument_parts)
    try:
        parsed_arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        parsed_arguments = None

    result: dict[str, Any] = {
        "scenario": name,
        "schema": schema,
        "reasoning_effort": reasoning_effort,
        "extra_body": extra_body,
        "tool_choice": tool_choice,
        "response_returned_ms": elapsed_ms(response_returned_at),
        "first_chunk_ms": elapsed_ms(first_chunk_at),
        "empty_chunk_count": empty_chunk_count,
        "first_empty_chunk_keys": first_empty_chunk_keys,
        "first_delta_keys": first_delta_keys,
        "delta_keys_seen": sorted(delta_key_names),
        "first_reasoning_ms": elapsed_ms(first_reasoning_at),
        "reasoning_chars": sum(len(part) for part in reasoning_parts),
        "first_tool_delta_ms": elapsed_ms(first_tool_delta_at),
        "function_name_complete_ms": elapsed_ms(function_name_complete_at),
        "first_argument_ms": elapsed_ms(first_argument_at),
        "last_argument_ms": elapsed_ms(last_argument_at),
        "stream_finished_ms": elapsed_ms(stream_finished_at),
        "first_argument_to_last_argument_ms": (
            round((last_argument_at - first_argument_at) * 1000, 1)
            if first_argument_at is not None and last_argument_at is not None
            else None
        ),
        "argument_fragment_count": len(argument_parts),
        "function_name": "".join(name_parts) or None,
        "finish_reason": finish_reason,
        "arguments": parsed_arguments,
        "content": "".join(content_parts) or None,
    }
    if show_fragments:
        result["fragments"] = fragments
    return result


async def run(args: argparse.Namespace) -> None:
    settings = load_settings()
    if not settings.llm_api_key or not settings.llm_model:
        raise SystemExit("LLM_API_KEY and LLM_MODEL must be configured")
    extra_body = None
    if args.extra_body_json:
        extra_body = json.loads(args.extra_body_json)
        if not isinstance(extra_body, dict):
            raise SystemExit("--extra-body-json must decode to a JSON object")

    async with AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=args.timeout,
    ) as client:
        for index in range(args.warmup):
            result = await run_once(
                client,
                model=settings.llm_model,
                text=args.text,
                name=f"{args.name}-warmup-{index + 1}",
                show_fragments=args.show_fragments,
                schema=args.schema,
                ordered_prompt=args.ordered_prompt,
                reasoning_effort=args.reasoning_effort,
                extra_body=extra_body,
                tool_choice=args.tool_choice,
            )
            print(json.dumps(result, ensure_ascii=False), flush=True)

        for index in range(args.repeat):
            suffix = f"-{index + 1}" if args.repeat > 1 else ""
            result = await run_once(
                client,
                model=settings.llm_model,
                text=args.text,
                name=f"{args.name}{suffix}",
                show_fragments=args.show_fragments,
                schema=args.schema,
                ordered_prompt=args.ordered_prompt,
                reasoning_effort=args.reasoning_effort,
                extra_body=extra_body,
                tool_choice=args.tool_choice,
            )
            print(json.dumps(result, ensure_ascii=False), flush=True)


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
