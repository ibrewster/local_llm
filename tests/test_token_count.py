#!/usr/bin/env python3
"""Token count profiler for the HA cache build flow.

Loads only the tokenizer (not the model weights), fetches live context
and tools from the HA MCP server, then counts how many tokens each
component contributes to the final cache prefix.

Run from the project root (using the llm_env venv):
    cd /Users/israel/Development/tts_pipeline
    llm_env/bin/python tests/test_token_count.py
"""

import asyncio
import importlib
import importlib.util
import json
import logging
import os
import re
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

# Ensure the project root is on the path so MLXOllama is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import MLXOllama submodules directly from their .py files, bypassing
# __init__.py which loads the full model weights.  This keeps the test
# fast and low-memory.
MLX_DIR = PROJECT_ROOT / "MLXOllama"

# Create a proper package namespace so relative imports (from . import config)
# resolve correctly without running __init__.py.
_pkg = types.ModuleType("MLXOllama")
_pkg.__path__ = [str(MLX_DIR)]
_pkg.__file__ = str(MLX_DIR / "__init__.py")
sys.modules["MLXOllama"] = _pkg


def _load_module(name: str, file: Path):
    """Load a single MLXOllama submodule from its .py file."""
    spec = importlib.util.spec_from_file_location(f"MLXOllama.{name}", str(file))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"MLXOllama.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


# Load config first (no heavy deps) — need HF_HOME before importing huggingface_hub
config = _load_module("config", MLX_DIR / "config.py")
os.environ["HF_HOME"] = config.HF_HOME
os.environ["HF_TOKEN"] = config.HF_TOKEN

# Now safe to import huggingface_hub — it will pick up HF_HOME
from huggingface_hub import snapshot_download
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from transformers import AutoTokenizer

# Load async_ttl_cache (needed by local_tools)
_load_module("async_ttl_cache", MLX_DIR / "async_ttl_cache.py")

# Load local_tools (depends on config, async_ttl_cache)
local_tools = _load_module("local_tools", MLX_DIR / "local_tools.py")

# Load mcp_client (depends on config, local_tools)
mcp_client = _load_module("mcp_client", MLX_DIR / "mcp_client.py")


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures (mirror cache_utils.py LiveEntity)
# ---------------------------------------------------------------------------

@dataclass
class LiveEntity:
    names: list[str]
    domain: str
    state: str
    areas: list[str]
    attributes: dict


def _build_entity(raw: dict) -> LiveEntity:
    names = [n.strip() for n in raw["names"].split(",")]
    areas = (
        [a.strip() for a in raw.get("areas", "").split(",")]
        if raw.get("areas")
        else []
    )
    return LiveEntity(
        names=names,
        domain=raw.get("domain", ""),
        state=raw.get("state", ""),
        areas=areas,
        attributes=raw.get("attributes", {}),
    )


# ---------------------------------------------------------------------------
# Fetch live context from HA MCP
# ---------------------------------------------------------------------------

async def fetch_live_context() -> list[LiveEntity]:
    """Call the HA GetLiveContext tool and parse the result."""
    from mcp.types import TextContent

    result = await mcp_client.MCP_CLIENT.call_tool(
        "homeassistant_homeassistant__GetLiveContext"
    )
    if not result.content or not isinstance(result.content[0], TextContent):
        raise ValueError("Expected a text response from Home Assistant")

    payload = json.loads(result.content[0].text)
    exposed_entities: str = payload["result"]
    exposed_entities = re.sub(
        r"^Live Context.*?\n", "", exposed_entities, flags=re.DOTALL
    ).strip()

    entities: list[LiveEntity] = []
    current: dict | None = None

    for line in exposed_entities.splitlines():
        if line.startswith("- names:"):
            if current:
                entities.append(_build_entity(current))
            names_raw = line.removeprefix("- names:").strip()
            current = {"names": names_raw, "attributes": {}}
        elif current is None:
            continue
        elif (m := re.match(r"^\s{2}(\w+):\s*(.*)", line)):
            key, val = m.group(1), m.group(2).strip().strip("'")
            if key != "attributes":
                current[key] = val
        elif (m := re.match(r"^\s{4}(\w+):\s*(.*)", line)):
            attr_key, attr_val = m.group(1), m.group(2).strip().strip("'")
            current["attributes"][attr_key] = attr_val or None

    if current:
        entities.append(_build_entity(current))

    return entities


# ---------------------------------------------------------------------------
# Fetch entity IDs from HA REST API
# ---------------------------------------------------------------------------

async def fetch_entity_ids() -> dict[str, str]:
    """Map friendly names to entity_ids via the HA REST API."""
    import httpx

    headers = {
        "Authorization": f"Bearer {config.HA_TOKEN}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{config.HA_URL}/api/states",
            headers=headers,
            timeout=10.0,
        )
        response.raise_for_status()

    friendly_to_id: dict[str, str] = {
        s["attributes"].get("friendly_name", "").lower(): s["entity_id"]
        for s in response.json()
    }
    return friendly_to_id


# ---------------------------------------------------------------------------
# Build the system prompt + entities text (same as create_ha_cache)
# ---------------------------------------------------------------------------

def build_system_prompt(entities: list[LiveEntity], entity_ids: dict[str, str]) -> str:
    """Assemble the full system prompt text with entity list appended."""
    lines: list[str] = []
    for entity in entities:
        for name in entity.names:
            if entity_id := entity_ids.get(name.lower()):
                entry = [
                    f"- names: {', '.join(entity.names)}",
                    f"  domain: {entity.domain}",
                    f"  entity_id: {entity_id}",
                ]
                if entity.areas:
                    entry.append(f"  areas: {', '.join(entity.areas)}")
                lines.append("\n".join(entry))
                break

    entities_text = "\n".join(lines)
    system_prompt = (
        Path(__file__).parent.parent / "MLXOllama" / "Prompts" / "HA_system.txt"
    ).read_text()
    system_prompt += f"\n{entities_text}"

    import time as _time

    date_string = f"The current date is {_time.strftime('%A, %B %-d, %Y')}\n"
    system_prompt = date_string + system_prompt
    return system_prompt


# ---------------------------------------------------------------------------
# Load tokenizer only (no model weights)
# ---------------------------------------------------------------------------

class _FakeProcessor:
    """Minimal wrapper so apply_chat_template sees processor.tokenizer."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def load_processor(model_path: str):
    """Load just the tokenizer from a local model snapshot (no model weights)."""
    local_path = Path(snapshot_download(repo_id=model_path, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(str(local_path))
    model_config = load_config(str(local_path))
    return _FakeProcessor(tokenizer), model_config


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

def count_tokens(text: str, tokenizer) -> int:
    """Encode text and return token count."""
    return len(tokenizer.encode(text))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    model_path = config.models[config.MAIN_MODEL]
    print(f"Model: {config.MAIN_MODEL}")
    print(f"Path:  {model_path}")
    print()

    # Load processor (tokenizer only — lightweight, no model weights)
    t0 = time.time()
    logger.info("Loading processor (tokenizer only)...")
    processor, model_config = load_processor(model_path)
    logger.info(f"Processor loaded in {time.time() - t0:.1f}s")
    print()

    # Fetch live context
    logger.info("Fetching live context from HA MCP...")
    t0 = time.time()
    entities = await fetch_live_context()
    logger.info(f"Fetched {len(entities)} entities in {time.time() - t0:.2f}s")

    # Fetch entity IDs
    logger.info("Fetching entity IDs from HA REST...")
    t0 = time.time()
    entity_ids = await fetch_entity_ids()
    logger.info(f"Fetched {len(entity_ids)} entity IDs in {time.time() - t0:.2f}s")
    print()

    # Build system prompt with entities
    system_prompt = build_system_prompt(entities, entity_ids)

    # Get tools list — build fresh from MCP server (don't rely on background refresh loop)
    logger.info("Fetching tools from MCP servers...")
    t0 = time.time()
    standard_tools = await mcp_client.build_standard_mcp_tools()
    logger.info(f"Fetched {len(standard_tools)} MCP tools in {time.time() - t0:.2f}s")

    # Merge with local tools (same as merge_local_tools(None))
    tools = list(standard_tools)
    local_tool_list = list(local_tools.LOCAL_TOOLS.values())
    tools.extend(local_tool_list)
    logger.info(f"Total tools (MCP + local): {len(tools)}")
    print()

    # -----------------------------------------------------------------------
    # Count tokens for each component
    # -----------------------------------------------------------------------

    # 1. System prompt text only (no tools, no chat template)
    sys_tokens = count_tokens(system_prompt, processor.tokenizer)
    sys_bytes = len(system_prompt.encode("utf-8"))

    # 2. Break down system prompt: base HA_system.txt vs entities appended
    ha_system_raw = (
        Path(__file__).parent.parent / "MLXOllama" / "Prompts" / "HA_system.txt"
    ).read_text()
    ha_system_tokens = count_tokens(ha_system_raw, processor.tokenizer)

    # The entities portion is everything after HA_system.txt content
    entities_text = system_prompt[len(ha_system_raw):]
    # But system_prompt has the date prepended, so let's be precise
    import time as _time
    date_string = f"The current date is {_time.strftime('%A, %B %-d, %Y')}\n"
    date_tokens = count_tokens(date_string, processor.tokenizer)
    entities_tokens = count_tokens(entities_text, processor.tokenizer)

    # 3. Tools schemas as JSON text
    tools_json = json.dumps(tools, indent=2, default=str)
    tools_bytes = len(tools_json.encode("utf-8"))
    # Tools are embedded by the chat template, not as raw JSON, so we need
    # to count them the way the template does — via the full template output.
    # But for a rough estimate, count the raw JSON tokens too.
    tools_raw_tokens = count_tokens(tools_json, processor.tokenizer)

    # 4. Full chat template with tools (the actual prefix that gets encoded)
    prefix_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "text", "text": ""}]},
    ]
    prefix_str = apply_chat_template(
        processor,
        model_config,
        prefix_messages,
        tools=tools,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    total_tokens = count_tokens(prefix_str, processor.tokenizer)
    total_bytes = len(prefix_str.encode("utf-8"))

    # 5. Full chat template WITHOUT tools (for comparison)
    prefix_str_no_tools = apply_chat_template(
        processor,
        model_config,
        prefix_messages,
        tools=None,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    no_tools_tokens = count_tokens(prefix_str_no_tools, processor.tokenizer)

    # 6. Tools-only contribution (difference)
    tools_contribution = total_tokens - no_tools_tokens

    # 7. Per-tool breakdown (top consumers)
    tool_token_counts = []
    for tool in tools:
        tool_name = tool.get("function", {}).get("name", "?")
        tool_text = json.dumps(tool, default=str)
        tool_tok = count_tokens(tool_text, processor.tokenizer)
        tool_token_counts.append((tool_name, tool_tok))

    tool_token_counts.sort(key=lambda x: x[1], reverse=True)

    # -----------------------------------------------------------------------
    # Print results
    # -----------------------------------------------------------------------

    print("=" * 70)
    print("TOKEN COUNT BREAKDOWN — HA Cache Prefix")
    print("=" * 70)
    print()
    print(f"  HA_system.txt base prompt:     {ha_system_tokens:>6} tokens  ({len(ha_system_raw):>6} bytes)")
    print(f"  Date string:                   {date_tokens:>6} tokens")
    print(f"  Live context entities:         {entities_tokens:>6} tokens  ({len(entities)} entities)")
    print(f"  --------------------------------")
    print(f"  System prompt total:           {sys_tokens:>6} tokens  ({sys_bytes:>6} bytes)")
    print()
    print(f"  Tools count:                   {len(tools):>6}")
    print(f"  Tools raw JSON:                {tools_raw_tokens:>6} tokens  ({tools_bytes:>6} bytes)")
    print(f"  Tools contribution (template): {tools_contribution:>6} tokens")
    print()
    print(f"  Chat template w/o tools:       {no_tools_tokens:>6} tokens")
    print(f"  Chat template WITH tools:      {total_tokens:>6} tokens  ({total_bytes:>6} bytes)")
    print()
    print("=" * 70)
    print("TOP 20 TOOLS BY TOKEN COUNT (raw JSON estimate)")
    print("=" * 70)
    for name, tok in tool_token_counts[:20]:
        print(f"  {tok:>6}  {name}")
    print()
    print(f"  ... ({len(tool_token_counts) - 20} more tools)" if len(tool_token_counts) > 20 else "")
    print()

    # Also show HA-MCP vs other tools breakdown
    # HA-MCP tools are prefixed "HA-MCP_ha_*" in the merged tools list
    ha_mcp_tools = [(n, t) for n, t in tool_token_counts if n.startswith("HA-MCP_")]
    other_tools = [(n, t) for n, t in tool_token_counts if not n.startswith("HA-MCP_")]
    ha_mcp_total = sum(t for _, t in ha_mcp_tools)
    other_total = sum(t for _, t in other_tools)
    print("=" * 70)
    print("TOOLS BY SOURCE (raw JSON estimate)")
    print("=" * 70)
    print(f"  HA-MCP tools (ha_*):           {len(ha_mcp_tools):>3} tools  {ha_mcp_total:>6} tokens")
    print(f"  Other tools:                   {len(other_tools):>3} tools  {other_total:>6} tokens")
    print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Total cache prefix tokens:     {total_tokens}")
    print(f"  Without tools:                 {no_tools_tokens}")
    print(f"  Tools add:                     {tools_contribution}  ({tools_contribution / total_tokens * 100:.1f}%)")
    print(f"  HA-MCP tools add (est):        {ha_mcp_total}  ({ha_mcp_total / total_tokens * 100:.1f}%)")
    print()


if __name__ == "__main__":
    asyncio.run(main())
