"""Tests for MLXOllama.mcp_client.MCPService."""
import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

# Ensure MLXOllama package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastmcp import FastMCP
from fastmcp.exceptions import ClientError, MCPError
from MLXOllama.mcp_client import MCPService


class TestMCPService(unittest.IsolatedAsyncioTestCase):
    """Unit and integration tests for MCPService."""

    async def asyncSetUp(self):
        # Create an in-memory FastMCP server with test tools
        self.server = FastMCP("test-mcp-server")

        @self.server.tool()
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        @self.server.tool()
        def echo(message: str) -> str:
            """Echo a message."""
            return message

        self.service = MCPService(self.server)

    async def asyncTearDown(self):
        await self.service.close()

    async def test_get_client_and_initialization(self):
        """Test client initialization and idempotent get_client calls."""
        self.assertFalse(self.service._initialized)
        client = await self.service.get_client()
        self.assertTrue(self.service._initialized)
        self.assertIsNotNone(client)

        # Subsequent call returns the same client instance without re-initializing
        client2 = await self.service.get_client()
        self.assertIs(client, client2)

    async def test_list_tools(self):
        """Test discovery of tools and updating of available_tools set."""
        tools = await self.service.list_tools()
        tool_names = {t.name for t in tools}
        self.assertIn("add", tool_names)
        self.assertIn("echo", tool_names)
        self.assertEqual(self.service.available_tools, {"add", "echo"})

    async def test_call_tool(self):
        """Test invoking an MCP tool and receiving results."""
        result = await self.service.call_tool("add", {"a": 10, "b": 32})
        self.assertIsNotNone(result)
        self.assertEqual(result.data, 42)

    async def test_call_tool_retry_on_connection_error(self):
        """Test automatic reset and retry upon encountering connection errors."""
        mock_client = AsyncMock()
        # First call fails with ConnectionError, retry succeeds
        mock_client.call_tool.side_effect = [
            ConnectionError("Lost connection to server"),
            MagicMock(data="recovered_result", content=[]),
        ]
        mock_client.__aenter__.return_value = mock_client
        mock_client.close = AsyncMock()

        with patch("MLXOllama.mcp_client.Client", return_value=mock_client):
            service = MCPService({"mcpServers": {}})
            result = await service.call_tool("echo", {"message": "hello"})

            self.assertEqual(result.data, "recovered_result")
            self.assertEqual(mock_client.call_tool.call_count, 2)
            await service.close()

    async def test_call_tool_retry_on_mcp_and_client_errors(self):
        """Test automatic reset and retry on MCPError and ClientError."""
        test_errors = [
            MCPError(code=-32603, message="Internal error"),
            ClientError("Client connection failed"),
            BrokenPipeError("Pipe broken"),
        ]
        for error_inst in test_errors:
            mock_client = AsyncMock()
            mock_client.call_tool.side_effect = [
                error_inst,
                MagicMock(data="success", content=[]),
            ]
            mock_client.__aenter__.return_value = mock_client
            mock_client.close = AsyncMock()

            with patch("MLXOllama.mcp_client.Client", return_value=mock_client):
                service = MCPService({"dummy": "config"})
                result = await service.call_tool("add", {"a": 1, "b": 2})
                self.assertEqual(result.data, "success")
                self.assertEqual(mock_client.call_tool.call_count, 2)
                await service.close()

    async def test_reset(self):
        """Test reset closes active client and constructs a fresh client instance."""
        client_initial = await self.service.get_client()
        self.assertTrue(self.service._initialized)

        await self.service.reset()
        self.assertFalse(self.service._initialized)
        self.assertIsNot(self.service._client, client_initial)

    async def test_close(self):
        """Test closing the service cleanly tears down the client."""
        await self.service.get_client()
        self.assertTrue(self.service._initialized)

        await self.service.close()
        self.assertFalse(self.service._initialized)


class TestMCPServiceMultiServer(unittest.IsolatedAsyncioTestCase):
    """Tests for multi-server isolation and reconnect behavior in MCPService."""

    def _make_mock_tool(self, name: str):
        tool = MagicMock()
        tool.name = name
        tool.model_copy = MagicMock(
            side_effect=lambda update=None: self._make_mock_tool(
                update["name"] if update and "name" in update else name
            )
        )
        return tool

    async def test_multi_server_tool_prefixing_and_routing(self):
        """Tools are prefixed by server name and routed back to the matching server."""
        ha_client = AsyncMock()
        ha_client.is_connected = MagicMock(return_value=True)
        ha_client.list_tools.return_value = [self._make_mock_tool("homeassistant__GetLiveContext")]
        ha_client.call_tool.return_value = MagicMock(is_error=False, content=[], data="ha_ok")

        other_client = AsyncMock()
        other_client.is_connected = MagicMock(return_value=True)
        other_client.list_tools.return_value = [self._make_mock_tool("get_state")]
        other_client.call_tool.return_value = MagicMock(is_error=False, content=[], data="other_ok")

        def client_factory(cfg):
            if "homeassistant" in cfg["mcpServers"]:
                return ha_client
            return other_client

        config = {
            "mcpServers": {
                "homeassistant": {"url": "http://ha.local/api/mcp"},
                "HA-MCP": {"url": "http://hamcp.local/mcp"},
            }
        }
        with patch("MLXOllama.mcp_client.Client", side_effect=client_factory):
            service = MCPService(config)
            tools = await service.list_tools()
            self.assertEqual(
                {t.name for t in tools},
                {"homeassistant_homeassistant__GetLiveContext", "HA-MCP_get_state"},
            )
            self.assertEqual(
                service.available_tools,
                {"homeassistant_homeassistant__GetLiveContext", "HA-MCP_get_state"},
            )

            res = await service.call_tool("homeassistant_homeassistant__GetLiveContext", {"x": 1})
            self.assertEqual(res.data, "ha_ok")
            ha_client.call_tool.assert_awaited_once_with(
                "homeassistant__GetLiveContext", {"x": 1}, raise_on_error=False
            )
            other_client.call_tool.assert_not_awaited()

            with self.assertRaises(ClientError):
                await service.call_tool("unknown_server_tool", {})

            await service.close()

    async def test_multi_server_recovers_only_disconnected_server(self):
        """When one backend drops its session, only that backend resets and retries."""
        ha_clients = []

        def make_ha_client():
            c = AsyncMock()
            c.is_connected = MagicMock(return_value=True)
            if not ha_clients:
                # First HA client simulates a server restart mid-call
                c.call_tool.side_effect = ConnectionError("Connection closed")
                c.list_tools.side_effect = ConnectionError("Connection closed")
            else:
                # Reconnected HA client succeeds
                c.call_tool.return_value = MagicMock(is_error=False, content=[], data="recovered")
                c.list_tools.return_value = [self._make_mock_tool("homeassistant__GetLiveContext")]
            ha_clients.append(c)
            return c

        sibling_client = AsyncMock()
        sibling_client.is_connected = MagicMock(return_value=True)
        sibling_client.list_tools.return_value = [self._make_mock_tool("ping")]

        def client_factory(cfg):
            if "homeassistant" in cfg["mcpServers"]:
                return make_ha_client()
            return sibling_client

        config = {
            "mcpServers": {
                "homeassistant": {"url": "http://ha.local/api/mcp"},
                "HA-MCP": {"url": "http://hamcp.local/mcp"},
            }
        }
        with patch("MLXOllama.mcp_client.Client", side_effect=client_factory):
            service = MCPService(config)

            # list_tools should reset only HA and succeed on retry
            tools = await service.list_tools()
            self.assertIn("homeassistant_homeassistant__GetLiveContext", {t.name for t in tools})
            self.assertIn("HA-MCP_ping", {t.name for t in tools})
            self.assertEqual(len(ha_clients), 2)
            sibling_client.close.assert_not_awaited()

            # Simulate HA session dropping again (is_connected() -> False)
            ha_clients[-1].is_connected.return_value = False
            res = await service.call_tool("homeassistant_homeassistant__GetLiveContext")
            self.assertEqual(res.data, "recovered")
            self.assertEqual(len(ha_clients), 3)
            sibling_client.close.assert_not_awaited()

            await service.close()

    async def test_multi_server_skips_down_server_without_wedging(self):
        """A temporarily unreachable server does not break healthy siblings and reconnects later."""
        ha_down = True

        def client_factory(cfg):
            c = AsyncMock()
            c.is_connected = MagicMock(return_value=True)
            if "homeassistant" in cfg["mcpServers"]:
                if ha_down:
                    c.__aenter__.side_effect = ConnectionError("HA rebooting")
                else:
                    c.list_tools.return_value = [self._make_mock_tool("homeassistant__GetLiveContext")]
            else:
                c.list_tools.return_value = [self._make_mock_tool("ok_tool")]
            return c

        config = {
            "mcpServers": {
                "homeassistant": {"url": "http://ha.local/api/mcp"},
                "HA-MCP": {"url": "http://hamcp.local/mcp"},
            }
        }
        with patch("MLXOllama.mcp_client.Client", side_effect=client_factory):
            service = MCPService(config)

            # First list_tools while HA is down still returns healthy sibling tools
            tools1 = await service.list_tools()
            self.assertEqual({t.name for t in tools1}, {"HA-MCP_ok_tool"})

            # Once HA is back up, the next list_tools reconnects cleanly
            ha_down = False
            tools2 = await service.list_tools()
            self.assertEqual(
                {t.name for t in tools2},
                {"homeassistant_homeassistant__GetLiveContext", "HA-MCP_ok_tool"},
            )
            await service.close()

    def test_tool_should_skip_matches_namespaced_ha_tools(self):
        """SKIPPED_MCP_TOOLS glob patterns match both legacy and domain-namespaced HA tools."""
        from MLXOllama.mcp_client import _tool_should_skip

        self.assertTrue(_tool_should_skip("homeassistant_homeassistant__GetLiveContext"))
        self.assertTrue(_tool_should_skip("homeassistant_GetLiveContext"))
        self.assertTrue(_tool_should_skip("homeassistant_media_player__HassMediaPause"))
        self.assertTrue(_tool_should_skip("homeassistant_media_player__HassMediaSearchAndPlay"))
        self.assertTrue(_tool_should_skip("HA-MCP_ha_get_state"))
        self.assertFalse(_tool_should_skip("homeassistant_intent__HassTurnOn"))
        self.assertFalse(_tool_should_skip("web_fetch_fetch"))



def test_mcp_service():
    """Top-level test function executing end-to-end verification of MCPService."""
    async def _runner():
        server = FastMCP("smoke-test-server")

        @server.tool()
        def ping() -> str:
            return "pong"

        service = MCPService(server)
        try:
            tools = await service.list_tools()
            assert "ping" in service.available_tools, "Tool 'ping' was not registered in available_tools"

            result = await service.call_tool("ping")
            assert result.data == "pong", f"Expected 'pong', got {result.data}"

            await service.reset()
            assert not service._initialized, "Service should not be initialized after reset"

            # Re-call after reset to verify re-initialization
            result2 = await service.call_tool("ping")
            assert result2.data == "pong", f"Expected 'pong' after reset, got {result2.data}"

            print("✅ test_mcp_service passed successfully.")
        finally:
            await service.close()

    asyncio.run(_runner())


if __name__ == "__main__":
    print("Running standalone test function...")
    test_mcp_service()
    print("\nRunning unittest suite...")
    unittest.main()
