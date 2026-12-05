"""boto3 plumbing shared by both Bedrock runtime APIs (Converse and InvokeModel).

A small LRU of ``bedrock-runtime`` clients keyed by connection config, a dedicated thread
pool for the blocking boto3 calls, and an async iterator over botocore's synchronous
EventStream.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator

import boto3
from botocore.config import Config as BotocoreConfig

from ttllm.config import settings

_CLIENT_CACHE: OrderedDict[str, Any] = OrderedDict()
_CLIENT_CACHE_MAX = 32

# Bedrock prompt prefill on large contexts can exceed botocore's 60s default read
# timeout before the first stream event arrives, so the default here is deliberately
# generous. Both timeouts are per-model tunable via config_json.
_DEFAULT_READ_TIMEOUT = 300
_DEFAULT_CONNECT_TIMEOUT = 10
_DEFAULT_MAX_ATTEMPTS = 3

# Dedicated thread pool for blocking boto3 Bedrock calls, so they don't
# contend with the asyncio default executor (which other libraries share).
_BEDROCK_EXECUTOR = ThreadPoolExecutor(max_workers=16, thread_name_prefix="bedrock")

# Beta that gates Anthropic's ``safeguards`` request field on Bedrock (without it Bedrock
# 400s with "safeguards: Extra inputs are not permitted"). The gateway doesn't forward the
# caller's ``anthropic-beta`` header, so it's implied here by the field's presence.
SAFEGUARDS_BETA = "dangerous-tool-use-2026-09-03"


def get_boto3_client(llm_model: Any) -> Any:
    config = llm_model.config_json or {}
    read_timeout = config.get("read_timeout", _DEFAULT_READ_TIMEOUT)
    connect_timeout = config.get("connect_timeout", _DEFAULT_CONNECT_TIMEOUT)
    max_attempts = config.get("retry_max_attempts", _DEFAULT_MAX_ATTEMPTS)
    cache_key = (
        f"{config.get('aws_profile', '')}:{config.get('aws_access_key_id', '')}:"
        f"{config.get('region', '')}:{config.get('endpoint_url', '')}:"
        f"{read_timeout}:{connect_timeout}:{max_attempts}"
    )

    if cache_key in _CLIENT_CACHE:
        _CLIENT_CACHE.move_to_end(cache_key)
        return _CLIENT_CACHE[cache_key]

    session_kwargs: dict[str, Any] = {}
    if config.get("aws_profile"):
        session_kwargs["profile_name"] = config["aws_profile"]
    if config.get("aws_access_key_id"):
        session_kwargs["aws_access_key_id"] = config["aws_access_key_id"]
        session_kwargs["aws_secret_access_key"] = config.get("aws_secret_access_key", "")
        if config.get("aws_session_token"):
            session_kwargs["aws_session_token"] = config["aws_session_token"]
    session_kwargs["region_name"] = config.get("region", settings.provider.default_region)

    # endpoint_url lets the client target a non-default endpoint (VPC interface
    # endpoint, LocalStack, or a test double). Omitted → boto3 uses the AWS default.
    client_kwargs: dict[str, Any] = {
        "config": BotocoreConfig(
            read_timeout=read_timeout,
            connect_timeout=connect_timeout,
            retries={"mode": "standard", "max_attempts": max_attempts},
        ),
    }
    if config.get("endpoint_url"):
        client_kwargs["endpoint_url"] = config["endpoint_url"]

    client = boto3.Session(**session_kwargs).client("bedrock-runtime", **client_kwargs)

    if len(_CLIENT_CACHE) >= _CLIENT_CACHE_MAX:
        _CLIENT_CACHE.popitem(last=False)
    _CLIENT_CACHE[cache_key] = client

    return client


_STREAM_SENTINEL = object()


async def _aiter_event_stream(
    stream: Any, loop: asyncio.AbstractEventLoop
) -> AsyncIterator[dict[str, Any]]:
    """Asynchronously iterate a synchronous botocore EventStream.

    Each ``next()`` is run on the Bedrock executor so the event loop is never
    blocked, and events are yielded incrementally as botocore decodes them.
    StopIteration is converted to a sentinel inside the worker thread — a raw
    StopIteration must never cross the executor boundary.
    """
    iterator = iter(stream)

    def _next_event() -> Any:
        try:
            return next(iterator)
        except StopIteration:
            return _STREAM_SENTINEL

    while True:
        event = await loop.run_in_executor(_BEDROCK_EXECUTOR, _next_event)
        if event is _STREAM_SENTINEL:
            return
        yield event
