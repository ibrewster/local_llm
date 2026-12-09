import asyncio
import fnmatch
import logging
from pathlib import Path
import shutil
import sys
from typing import Any, List, Dict, Optional

import anyio
import httpx
from fastmcp.client import Client
from fastmcp.exceptions import MCPError, ClientError

from . import config, local_tools

# Transport / session failures that warrant resetting the MCP client and retrying once.
_RECONNECT_ERRORS = (
    MCPError,
    ClientError,
    ConnectionError,
    BrokenPipeError,
    TimeoutError,
    OSError,
    RuntimeError,
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    httpx.HTTPError,
    ExceptionGroup,
)


def _is_client_disconnected(client: Any) -> bool:
    """Return True if a FastMCP Client's underlying session has dropped."""
    is_connected = getattr(client, "is_connected", None)
    if callable(is_connected) and is_connected() is False:
        return True
    session_state = getattr(client, "_session_state", None)
    session_task = getattr(session_state, "session_task", None)
    if isinstance(session_task, asyncio.Task) and session_task.done():
        return True
    return False


class _ServerConnection:
    """Manages a single direct FastMCP Client for one configured MCP server.

    Using one Client per server avoids FastMCP's composite MCPRouter /
    StatefulProxyClient layer, which can permanently wedge with a nesting
    counter error and silently swallow provider failures when a backend
    server (such as Home Assistant) restarts.
    """

    def __init__(self, name: str, single_server_config: dict[str, Any]):
        self.name = name
        self.config = single_server_config
        self._client = None
        self._initialized = False
        self._lock = asyncio.Lock()

    async def _teardown_locked(self):
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                pass
            self._client = None
        self._initialized = False

    async def get_client(self):
        async with self._lock:
            if self._initialized and (
                self._client is None or _is_client_disconnected(self._client)
            ):
                logging.info(f"MCP server '{self.name}' session dropped; reconnecting")
                await self._teardown_locked()
            if not self._initialized:
                self._client = Client(self.config)
                try:
                    await self._client.__aenter__()
                    self._initialized = True
                except Exception:
                    await self._teardown_locked()
                    raise
            return self._client

    async def reset(self):
        async with self._lock:
            await self._teardown_locked()

    async def close(self):
        async with self._lock:
            await self._teardown_locked()


class MCPService:
    def __init__(self, config):
        self.config = config
        self._initialized = False
        self._lock = asyncio.Lock()
        self.available_tools = set()

        multi_configs = self._extract_multi_server_configs(config)
        if multi_configs is not None:
            self._multi_server = True
            self._servers: dict[str, _ServerConnection] = {
                name: _ServerConnection(name, single_cfg)
                for name, single_cfg in multi_configs.items()
            }
            # Longest prefix first so overlapping server names resolve unambiguously
            self._server_prefixes = sorted(self._servers.keys(), key=len, reverse=True)
            self._client = None
        else:
            self._multi_server = False
            self._servers = {}
            self._server_prefixes = []
            self._client = Client(self.config)

    @staticmethod
    def _extract_multi_server_configs(cfg: Any) -> Optional[dict[str, dict[str, Any]]]:
        if (
            isinstance(cfg, dict)
            and isinstance(cfg.get("mcpServers"), dict)
            and len(cfg["mcpServers"]) > 1
        ):
            return {
                name: {"mcpServers": {name: server_cfg}}
                for name, server_cfg in cfg["mcpServers"].items()
            }
        return None

    def _resolve_tool(self, tool_name: str) -> tuple[Optional[str], str]:
        for server_name in self._server_prefixes:
            prefix = f"{server_name}_"
            if tool_name.startswith(prefix):
                return server_name, tool_name[len(prefix):]
        return None, tool_name

    async def get_client(self):
        """Ensures the client (or per-server clients) is connected before returning."""
        if self._multi_server:
            connected = {}
            for name, conn in self._servers.items():
                try:
                    connected[name] = await conn.get_client()
                except Exception as e:
                    logging.warning(f"Failed to connect to MCP server '{name}', skipping: {e}")
            self._initialized = True
            return connected

        async with self._lock:
            if self._initialized and _is_client_disconnected(self._client):
                logging.info("MCP client session dropped; reconnecting")
                try:
                    await self._client.close()
                except Exception:
                    pass
                self._initialized = False
                self._client = Client(self.config)
            if not self._initialized:
                try:
                    await self._client.__aenter__()
                    self._initialized = True
                except Exception:
                    try:
                        await self._client.close()
                    except Exception:
                        pass
                    self._client = Client(self.config)
                    raise
            return self._client

    async def reset(self):
        """Resets the client connection and state."""
        if self._multi_server:
            for conn in self._servers.values():
                await conn.reset()
            self._initialized = False
            return

        async with self._lock:
            if self._initialized:
                try:
                    await self._client.close()
                except Exception:
                    pass
                self._initialized = False
            self._client = Client(self.config)

    async def call_tool(self, tool_name, tool_args=None):
        if self._multi_server:
            server_name, backend_tool = self._resolve_tool(tool_name)
            if server_name is None:
                raise ClientError(f"Unknown MCP tool: {tool_name}")
            conn = self._servers[server_name]
            try:
                client = await conn.get_client()
                return await client.call_tool(backend_tool, tool_args, raise_on_error=False)
            except _RECONNECT_ERRORS as e:
                logging.warning(
                    f"MCP call_tool('{tool_name}') failed on '{server_name}' ({e}); resetting and retrying once"
                )
                await conn.reset()
                client = await conn.get_client()
                return await client.call_tool(backend_tool, tool_args, raise_on_error=False)

        try:
            client = await self.get_client()
            return await client.call_tool(tool_name, tool_args, raise_on_error=False)
        except _RECONNECT_ERRORS:
            # If server restarted or connection dropped, reset and retry once
            await self.reset()
            client = await self.get_client()
            return await client.call_tool(tool_name, tool_args, raise_on_error=False)

    async def list_tools(self):
        if self._multi_server:
            all_tools = []
            for server_name, conn in self._servers.items():
                try:
                    client = await conn.get_client()
                    server_tools = await client.list_tools()
                except _RECONNECT_ERRORS as e:
                    logging.warning(
                        f"MCP list_tools failed on '{server_name}' ({e}); resetting and retrying once"
                    )
                    await conn.reset()
                    try:
                        client = await conn.get_client()
                        server_tools = await client.list_tools()
                    except Exception as retry_err:
                        logging.warning(
                            f"MCP server '{server_name}' unavailable during list_tools: {retry_err}"
                        )
                        await conn.reset()
                        continue

                for tool in server_tools:
                    prefixed_name = f"{server_name}_{tool.name}"
                    if hasattr(tool, "model_copy"):
                        tool = tool.model_copy(update={"name": prefixed_name})
                    else:
                        tool.name = prefixed_name
                    all_tools.append(tool)

            self.available_tools = {tool.name for tool in all_tools}
            return all_tools

        try:
            client = await self.get_client()
            tools = await client.list_tools()
        except _RECONNECT_ERRORS:
            await self.reset()
            client = await self.get_client()
            tools = await client.list_tools()
        self.available_tools = {tool.name for tool in tools}
        return tools

    async def close(self):
        if self._multi_server:
            for conn in self._servers.values():
                await conn.close()
            self._initialized = False
            return

        async with self._lock:
            if self._initialized:
                await self._client.close()
                self._initialized = False



# ---------------------------------------------------------------------------
# Configuration & Singleton
# ---------------------------------------------------------------------------

_venv_uvx = Path(sys.executable).parent / "uvx"
_UVX_BIN = str(_venv_uvx) if _venv_uvx.is_file() else (shutil.which("uvx") or "uvx")

MCP_CLIENT_CONFIG = {
    "mcpServers": {
        "homeassistant": {
            "url": "http://10.27.81.207:8123/api/mcp",
            "headers": {
                "Authorization": f"Bearer {config.HA_TOKEN}"
            }
        },
        "HA-MCP": {
            "url": "http://10.27.81.207:9584/private_Mj4Aa5j0ba8NrDJJliaohw",
        },
        "web_fetch": {
            "command": _UVX_BIN,
            "args": ["mcp-server-fetch"]
        },
    }
}

MCP_CLIENT = MCPService(MCP_CLIENT_CONFIG)

# Standard MCP tools list — pre-computed at startup, used by merge_local_tools
STANDARD_MCP_TOOLS: List[Dict] = []

SKIPPED_MCP_TOOLS = {
    'homeassistant_*GetLiveContext',
    'MCPAssist_perform_action',
    'homeassistant_*HassMediaSearchAndPlay',
    'homeassistant_*HassMediaPause',
    # Wildcard patterns (using glob syntax) to exclude entire tool groups
    'HA-MCP_*',
}


# ---------------------------------------------------------------------------
# Tool management
# ---------------------------------------------------------------------------

def _tool_should_skip(tool_name: str) -> bool:
    """Check if a tool name matches any skip pattern.
    
    Supports both exact matches and glob-style wildcards (e.g., 'HA-MCP_*').
    """
    for pattern in SKIPPED_MCP_TOOLS:
        if fnmatch.fnmatch(tool_name, pattern):
            return True
    return False


async def build_standard_mcp_tools() -> List[Dict]:
    """Fetch and transform MCP tools into OpenAI-compatible format.

    Returns a list of tool schemas with skipped tools filtered out.
    Used by ``mcp_tools_refresh_loop`` to periodically refresh
    ``STANDARD_MCP_TOOLS``.
    """
    raw = await MCP_CLIENT.list_tools()
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in raw
        if not _tool_should_skip(tool.name)
    ]


async def mcp_tools_refresh_loop():
    """Background task that periodically refreshes the standard MCP tools list.

    Runs every ``config.MCP_TOOLS_REFRESH_INTERVAL`` seconds, fetching the
    latest MCP tools and updating ``STANDARD_MCP_TOOLS`` so that
    ``merge_local_tools`` always sees a recent list without any per-request
    async overhead.
    """
    while True:
        try:
            global STANDARD_MCP_TOOLS
            refreshed = await build_standard_mcp_tools()
            if refreshed or not STANDARD_MCP_TOOLS:
                STANDARD_MCP_TOOLS = refreshed
                logging.info(f"Refreshed {len(STANDARD_MCP_TOOLS)} standard MCP tools")
            else:
                logging.warning(
                    f"MCP tools refresh returned 0 tools; keeping existing {len(STANDARD_MCP_TOOLS)} standard MCP tools"
                )
        except Exception as e:
            logging.error(f"MCP tools refresh failed: {e}", exc_info=True)
        await asyncio.sleep(config.MCP_TOOLS_REFRESH_INTERVAL)


def merge_local_tools(
    tools: Optional[List[Dict]],
    include: Optional[List[str]] = None,
) -> Optional[List[Dict]]:
    """Merge selected server-side tools into the client-provided tools list.

    ``include`` selects from ``"STANDARD_MCP_TOOLS"`` and ``"local_tools"``.
    By default, both are included to preserve the existing behavior. When the
    client already supplied a tools list, duplicates are skipped by tool name
    so the client's version takes precedence.

    Returns a new list (or ``None`` when no tools are involved).
    """
    available_tools = {
        "STANDARD_MCP_TOOLS": STANDARD_MCP_TOOLS,
        "local_tools": list(local_tools.LOCAL_TOOLS.values()),
    }
    if include is None:
        include = ["STANDARD_MCP_TOOLS", "local_tools"]
    unknown_includes = set(include) - available_tools.keys()
    if unknown_includes:
        sources = ", ".join(sorted(unknown_includes))
        raise ValueError(f"Unknown tool source(s): {sources}")
    all_server_tools = [
        schema for source in include for schema in available_tools[source]
    ]

    if tools is None:
        return list(all_server_tools)

    client_names = {t.get("function", {}).get("name") for t in tools}
    merged = list(tools)  # shallow copy to avoid mutating the caller
    for schema in all_server_tools:
        if schema["function"]["name"] not in client_names:
            merged.append(schema)
    return merged