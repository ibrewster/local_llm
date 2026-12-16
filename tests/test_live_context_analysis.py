#!/usr/bin/env python3
"""Analyze the Live Context entity list to find "heavy" device contributors.

Groups entities by domain and by device/integration pattern, then ranks
them by token count and entity count to identify which devices dump the
most entities into the context without clear value to the LLM.

Run from the project root (using the llm_env venv):
    cd /Users/israel/Development/tts_pipeline
    llm_env/bin/python tests/test_live_context_analysis.py
"""

import asyncio
import importlib
import importlib.util
import json
import logging
import os
import re
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from dataclasses import dataclass

# Ensure the project root is on the path so MLXOllama is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Create a proper package namespace so relative imports resolve correctly
MLX_DIR = PROJECT_ROOT / "MLXOllama"
_pkg = types.ModuleType("MLXOllama")
_pkg.__path__ = [str(MLX_DIR)]
_pkg.__file__ = str(MLX_DIR / "__init__.py")
sys.modules["MLXOllama"] = _pkg

def _load_module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(f"MLXOllama.{name}", str(file))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"MLXOllama.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod

# Load config first
config = _load_module("config", MLX_DIR / "config.py")
os.environ["HF_HOME"] = config.HF_HOME
os.environ["HF_TOKEN"] = config.HF_TOKEN

from transformers import AutoTokenizer

# Load async_ttl_cache and local_tools
_load_module("async_ttl_cache", MLX_DIR / "async_ttl_cache.py")
local_tools = _load_module("local_tools", MLX_DIR / "local_tools.py")
mcp_client = _load_module("mcp_client", MLX_DIR / "mcp_client.py")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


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


def extract_device_group(entity: LiveEntity) -> str:
    """Extract a device group name from entity names.
    
    Heuristic: take the first name, strip the last word (which is usually
    the attribute like 'On/Off', 'Brightness', 'Temperature'), and use
    the remaining part as the device group.
    """
    if not entity.names:
        return "unknown"
    
    name = entity.names[0]
    # Common attribute suffixes to strip
    suffixes = [
        "On/Off", "Brightness", "Temperature", "Humidity", "Battery",
        "State", "Power", "Speed", "Volume", "Mute", "Volume level",
        "Volume muted", "Color temp", "Color", "Position", "Target",
        "Current", "Set", "Mode", "Fan mode", "Oscillation",
        "Preset mode", "Swing mode", "Action", "Last updated",
        "Friendly name", "Icon", "Unit of measurement",
        "Device class", "Context", "Entity id",
    ]
    
    # Split by comma for multi-name entities, take the first name
    parts = name.split(",")
    base = parts[0].strip()
    
    # Try to extract area + device name by removing common suffixes
    for suffix in suffixes:
        if base.endswith(f" {suffix}"):
            base = base[:-len(suffix)].strip()
            break
    
    # Also handle "Area - Device - Attribute" pattern
    if " - " in base:
        parts = base.split(" - ")
        if len(parts) >= 2:
            # Keep area + device, drop the attribute part
            base = " - ".join(parts[:-1]).strip()
    
    return base if base else "unknown"


def count_tokens(text: str, tokenizer: AutoTokenizer) -> int:
    """Count tokens in a text string."""
    return len(tokenizer.encode(text))


def format_entity_text(entity: LiveEntity) -> str:
    """Format a single entity as it appears in the live context."""
    lines = [f"- names: {', '.join(entity.names)}"]
    if entity.domain:
        lines.append(f"  domain: {entity.domain}")
    if entity.state:
        lines.append(f"  state: '{entity.state}'")
    if entity.areas:
        lines.append(f"  areas: {', '.join(entity.areas)}")
    if entity.attributes:
        lines.append("  attributes:")
        for k, v in entity.attributes.items():
            lines.append(f"    {k}: '{v}'")
    return "\n".join(lines)


async def main():
    print("=" * 70)
    print("LIVE CONTEXT ENTITY ANALYSIS")
    print("=" * 70)
    
    # Fetch entities
    print("\nFetching live context from HA MCP server...")
    entities = await fetch_live_context()
    print(f"Fetched {len(entities)} entities")
    
    # Load tokenizer
    print("Loading tokenizer...")
    model_path = config.models[config.MAIN_MODEL]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # --- Analysis 1: By domain ---
    print("\n" + "=" * 70)
    print("ENTITIES BY DOMAIN")
    print("=" * 70)
    
    by_domain = defaultdict(list)
    for entity in entities:
        by_domain[entity.domain].append(entity)
    
    domain_tokens = {}
    for domain, ents in sorted(by_domain.items(), key=lambda x: -len(x[1])):
        domain_text = "\n".join(format_entity_text(e) for e in ents)
        tokens = count_tokens(domain_text, tokenizer)
        domain_tokens[domain] = tokens
    
    print(f"\n{'Domain':<25} {'Count':>6} {'Tokens':>8} {'% Tokens':>9} {'Avg Tokens':>11}")
    print("-" * 70)
    total_tokens = sum(domain_tokens.values())
    for domain, tokens in sorted(domain_tokens.items(), key=lambda x: -x[1]):
        ents = by_domain[domain]
        pct = tokens / total_tokens * 100 if total_tokens else 0
        avg = tokens / len(ents) if ents else 0
        print(f"{domain:<25} {len(ents):>6} {tokens:>8} {pct:>8.1f}% {avg:>11.1f}")
    
    # --- Analysis 2: By device group ---
    print("\n" + "=" * 70)
    print("TOP 30 HEAVIEST DEVICE GROUPS BY TOKEN COUNT")
    print("=" * 70)
    
    by_device = defaultdict(list)
    for entity in entities:
        group = extract_device_group(entity)
        by_device[group].append(entity)
    
    device_tokens = {}
    for group, ents in by_device.items():
        group_text = "\n".join(format_entity_text(e) for e in ents)
        tokens = count_tokens(group_text, tokenizer)
        device_tokens[group] = tokens
    
    print(f"\n{'Device Group':<45} {'Count':>6} {'Tokens':>8} {'% Tokens':>9}")
    print("-" * 70)
    for group, tokens in sorted(device_tokens.items(), key=lambda x: -x[1])[:30]:
        ents = by_device[group]
        pct = tokens / total_tokens * 100 if total_tokens else 0
        print(f"{group:<45} {len(ents):>6} {tokens:>8} {pct:>8.1f}%")
    
    # --- Analysis 3: Entities with many attributes ---
    print("\n" + "=" * 70)
    print("ENTITIES WITH MOST ATTRIBUTES (potential token hogs)")
    print("=" * 70)
    
    attr_counts = []
    for entity in entities:
        group = extract_device_group(entity)
        attr_count = len(entity.attributes)
        entity_text = format_entity_text(entity)
        tokens = count_tokens(entity_text, tokenizer)
        attr_counts.append((entity, group, attr_count, tokens))
    
    attr_counts.sort(key=lambda x: -x[3])
    
    print(f"\n{'Entity Names':<45} {'Domain':<15} {'Attrs':>6} {'Tokens':>8}")
    print("-" * 70)
    for entity, group, attr_count, tokens in attr_counts[:20]:
        name_display = entity.names[0] if entity.names else "?"
        if len(name_display) > 44:
            name_display = name_display[:41] + "..."
        print(f"{name_display:<45} {entity.domain:<15} {attr_count:>6} {tokens:>8}")
    
    # --- Analysis 4: Summary ---
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total entities: {len(entities)}")
    print(f"Total domains: {len(by_domain)}")
    print(f"Total device groups: {len(by_device)}")
    print(f"Total tokens: {total_tokens}")
    print(f"Average tokens per entity: {total_tokens / len(entities):.1f}" if entities else "N/A")
    
    # Identify candidates for exclusion
    print("\n" + "=" * 70)
    print("CANDIDATES FOR EXCLUSION (high token count, low LLM value)")
    print("=" * 70)
    
    # Domains that are typically not useful for voice control
    low_value_domains = {
        "sensor": "Raw sensor data rarely needed for voice commands",
        "binary_sensor": "Binary states rarely actionable via voice",
        "number": "Numeric setpoints usually handled by other tools",
        "input_number": "UI input helpers, not voice-relevant",
        "input_boolean": "UI input helpers, not voice-relevant",
        "input_select": "UI input helpers, not voice-relevant",
        "input_text": "UI input helpers, not voice-relevant",
        "person": "Person tracking rarely actionable",
        "zone": "Zone definitions rarely needed",
        "sun": "Sun state is predictable",
        "weather": "Weather has dedicated tools",
        "calendar": "Calendars have dedicated tools",
        "todo": "Todo has dedicated tools",
        "conversation": "Conversation queries have dedicated tools",
        "scene": "Scenes are actionable but few in count",
        "script": "Scripts are actionable but few in count",
        "automation": "Automations managed via HA-MCP",
        "update": "Update entities are noisy",
        "vacuum": "Vacuum has dedicated tools",
        "camera": "Camera has dedicated tools",
    }
    
    print("\nDomains with low voice-control value:")
    print(f"{'Domain':<25} {'Count':>6} {'Tokens':>8} {'% Tokens':>9} {'Reason'}")
    print("-" * 70)
    saved_tokens = 0
    for domain, tokens in sorted(domain_tokens.items(), key=lambda x: -x[1]):
        if domain in low_value_domains:
            ents = by_domain[domain]
            pct = tokens / total_tokens * 100 if total_tokens else 0
            saved_tokens += tokens
            print(f"{domain:<25} {len(ents):>6} {tokens:>8} {pct:>8.1f}%  {low_value_domains[domain]}")
    
    print(f"\nTotal tokens savable by excluding low-value domains: {saved_tokens} ({saved_tokens/total_tokens*100:.1f}%)")
    print(f"Remaining tokens: {total_tokens - saved_tokens}")


if __name__ == "__main__":
    asyncio.run(main())
