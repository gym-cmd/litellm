"""Opt-in forwarding of the client's ``params._meta`` to an upstream MCP server.

By default the gateway sends the upstream only its own ``_meta`` (a progress token on
the legacy handshake; the 2026-07-28 envelope stamped by the client session). A server
with ``forward_client_meta: true`` also receives the client's custom keys, which servers
use for correlation and capability hints (for example ``openai/session`` or
``openai/userLocation`` from ChatGPT). See #51171.

Keys the protocol or the gateway own are never forwarded:

- ``progressToken``: the gateway relays progress through its own token.
- ``traceparent`` / ``tracestate`` / ``baggage``: the gateway's own trace context.
- ``io.modelcontextprotocol/*``: the protocol envelope of the gateway's own upstream
  connection (version, client info, capabilities, log level, ...).

Client capabilities are a separate opt-in. The gateway declares its own capabilities and
client info to an upstream, so a server that adapts to the caller (for example an MCP Apps
server that only returns UI for a client declaring ``io.modelcontextprotocol/ui``) never
sees what the caller supports. ``forward_client_extensions`` names the extension
identifiers whose client-declared settings the gateway repeats in its own capabilities
toward that server. Nothing else of the client's capabilities, and never its client info,
is forwarded.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from mcp.types import ClientCapabilities, RequestParamsMeta

from litellm._logging import verbose_logger

if TYPE_CHECKING:
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

RESERVED_KEYS: Final = frozenset({"progressToken", "progress_token", "traceparent", "tracestate", "baggage"})
RESERVED_PREFIX: Final = "io.modelcontextprotocol/"
MAX_FORWARDED_META_BYTES: Final = 16 * 1024


def _fits(server: MCPServer, what: str, forwarded: Mapping[str, object]) -> bool:
    try:
        size: Final = len(json.dumps(forwarded, default=str).encode())
    except (TypeError, ValueError):
        verbose_logger.warning("MCP: client %s for %s is not JSON-serialisable; not forwarded", what, server.name)
        return False
    if size > MAX_FORWARDED_META_BYTES:
        verbose_logger.warning(
            "MCP: client %s for %s is %s bytes (limit %s); not forwarded",
            what,
            server.name,
            size,
            MAX_FORWARDED_META_BYTES,
        )
        return False
    return True


def client_meta_for_upstream(server: MCPServer, client_meta: RequestParamsMeta | None) -> RequestParamsMeta | None:
    """The client's forwardable ``_meta`` keys for ``server``, or ``None``.

    ``client_meta`` is the ``_meta`` of the client's own ``tools/call``. ``None`` when the
    server has not opted in, the call carried no ``_meta``, or nothing forwardable remains.
    An oversized result is dropped as a whole (never truncated) so the upstream never sees
    a partial object.
    """
    if not getattr(server, "forward_client_meta", False) or not client_meta:
        return None
    forwarded: Final = {
        key: value
        for key, value in client_meta.items()
        if key not in RESERVED_KEYS and not key.startswith(RESERVED_PREFIX)
    }
    if not forwarded or not _fits(server, "_meta", forwarded):
        return None
    return RequestParamsMeta(**forwarded)


def client_extensions_for_upstream(
    server: MCPServer, client_capabilities: ClientCapabilities | None
) -> Mapping[str, Mapping[str, object]] | None:
    """The client's settings for the extensions ``server`` forwards, or ``None``.

    ``client_capabilities`` is what the client declared to the gateway: on ``initialize``
    for a session, or in the request envelope on 2026-07-28. Only identifiers listed in the
    server's ``forward_client_extensions`` are returned, each with the client's own settings
    object. ``None`` when the server forwards none, the client declared none of them, or
    the result is oversized (dropped whole, never truncated).
    """
    allowed: Final = frozenset(server.forward_client_extensions)
    declared: Final = client_capabilities.extensions if client_capabilities is not None else None
    if not allowed or not declared:
        return None
    forwarded: Final = {identifier: settings for identifier, settings in declared.items() if identifier in allowed}
    if not forwarded or not _fits(server, "extensions", forwarded):
        return None
    return forwarded
