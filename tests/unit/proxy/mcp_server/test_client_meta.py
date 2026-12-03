from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolRequestParams, CallToolResult

from litellm.proxy.mcp_server.client_meta import (
    MAX_FORWARDED_META_BYTES,
    client_meta_for_upstream,
)
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _server(forward: bool) -> SimpleNamespace:
    return SimpleNamespace(name="srv", forward_client_meta=forward)


CLIENT_META = {
    "openai/session": "v1/abc",
    "openai/userLocation": {"city": "London"},
    "progressToken": 7,
    "progress_token": 7,
    "traceparent": "00-aaaa-bbbb-01",
    "tracestate": "x=y",
    "baggage": "litellm.team.id=spoof",
    "io.modelcontextprotocol/clientInfo": {"name": "chatgpt", "version": "1"},
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
}


def test_off_by_default():
    assert client_meta_for_upstream(_server(False), CLIENT_META) is None
    assert MCPServer(server_id="s", name="s", transport=MCPTransport.http).forward_client_meta is False


def test_forwards_only_custom_keys():
    assert client_meta_for_upstream(_server(True), CLIENT_META) == {
        "openai/session": "v1/abc",
        "openai/userLocation": {"city": "London"},
    }


@pytest.mark.parametrize("meta", [None, {}])
def test_no_meta(meta):
    assert client_meta_for_upstream(_server(True), meta) is None


def test_only_reserved_keys_gives_none():
    meta = {"progressToken": 1, "io.modelcontextprotocol/clientInfo": {}}
    assert client_meta_for_upstream(_server(True), meta) is None


def test_reads_the_parsed_request_meta():
    params = CallToolRequestParams.model_validate(
        {"name": "tool", "_meta": {"openai/session": "v1/abc", "progressToken": 3}}
    )
    assert client_meta_for_upstream(_server(True), params.meta) == {"openai/session": "v1/abc"}


def test_oversized_meta_is_dropped_whole():
    big = {"openai/blob": "x" * (MAX_FORWARDED_META_BYTES + 1), "openai/session": "v1/abc"}
    assert client_meta_for_upstream(_server(True), big) is None


def test_unserialisable_meta_is_dropped_whole():
    loop: dict[str, object] = {"openai/session": "v1/abc"}
    loop["openai/self"] = loop
    assert client_meta_for_upstream(_server(True), loop) is None


def test_result_is_a_copy():
    meta = {"openai/session": "v1/abc"}
    out = client_meta_for_upstream(_server(True), meta)
    assert out == meta
    assert out is not meta


async def _upstream_call_meta(forward: bool) -> object:
    server = MCPServer(
        server_id="meta-server",
        name="meta_server",
        url="https://example.invalid/mcp",
        transport=MCPTransport.http,
        forward_client_meta=forward,
    )
    client = AsyncMock()
    client.call_tool = AsyncMock(return_value=CallToolResult(content=[]))
    manager = MCPServerManager()
    manager.create_mcp_client = AsyncMock(return_value=client)
    await manager._call_regular_mcp_tool(
        mcp_server=server,
        original_tool_name="tool",
        arguments={},
        tasks=[],
        mcp_auth_header=None,
        mcp_server_auth_headers=None,
        oauth2_headers=None,
        raw_headers=None,
        proxy_logging_obj=None,
        client_meta=CLIENT_META,
    )
    return client.call_tool.await_args.args[0].meta


@pytest.mark.asyncio
async def test_tool_call_carries_client_meta_when_server_opts_in():
    assert await _upstream_call_meta(forward=True) == {
        "openai/session": "v1/abc",
        "openai/userLocation": {"city": "London"},
    }


@pytest.mark.asyncio
async def test_tool_call_carries_no_client_meta_by_default():
    assert await _upstream_call_meta(forward=False) is None
