import asyncio
import datetime
import httpx
import json
import logging
import re
import time

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, cast

import xxhash

from mcp.types import TextContent
import mlx.core as mx
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.apc import APCManager, DiskBlockStore

from aiocache import cached
from mlx_vlm.models import cache as vlm_cache

from . import utils, config, mcp_client, apple_music, weather
from .utils import inference_worker

static_caches = {}
static_cache_metadata = {}


class VLMCacheLRU:
    """APC-backed longest-prefix cache using mlx-vlm cache objects."""

    def __init__(self):
        self._managers = {}

    def _manager(self, model):
        if model not in self._managers:
            disk = DiskBlockStore(
                Path(config.CACHE_PATH) / "APC",
                namespace=model,
                max_bytes=200 * (1 << 30),
            )
            self._managers[model] = APCManager(num_blocks=4096, disk=disk)
        return self._managers[model]

    def fetch_nearest_cache(self, model, tokens):
        cache, prefix = self._manager(model).lookup_exact_cache(tokens)
        if cache is None or prefix == 0:
            return None, tokens
        cache_offsets = [
            int(entry.offset)
            for entry in cache
            if hasattr(entry, "offset")
        ]
        cached_tokens = min(cache_offsets, default=prefix)
        consumed = max(prefix, cached_tokens)
        if consumed > len(tokens):
            logging.warning("More tokens consumed than available! Falling back to default prefix")
            return cache, tokens[prefix:]
        return cache, tokens[consumed:]

    def insert_cache(self, model, tokens, cache):
        self._manager(model).store_exact_cache(tokens, cache)

dynamic_cache = VLMCacheLRU()
state_cache = {}

logging.getLogger("httpx").setLevel(logging.WARNING)

_background_tasks = set()

HA_MARKER = "####HOME ASSISTANT REQUEST####"
MORNING_MARKER = "#####MORNING#####"
BEDTIME_MARKER = "###BEDTIME###"
OPENWEBUI_MARKER = "###OPENWEBUI###"


def make_openwebui_cache_signature(first_prompt: str, tools) -> str:
    """Return a stable identity for the inputs baked into an Open WebUI cache."""
    cache_inputs = json.dumps(
        {"first_prompt": first_prompt, "tools": tools or []},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return xxhash.xxh64(cache_inputs.encode()).hexdigest()


async def get_cache(model_info, messages, tools, thinking:bool=True, images:list|None=None):
    first_content = messages[0].get('content', '')
    first_prompt = first_content if isinstance(first_content, str) else " ".join(
        item.get("text", "") for item in first_content
        if isinstance(item, dict) and item.get("type") in ("text", "input_text")
    )

    is_ha = HA_MARKER in first_prompt
    if is_ha:
        thinking=False

    is_openwebui = OPENWEBUI_MARKER in first_prompt

    processor = utils.get_request_processor(model_info)
    model = model_info["model"]
    model_name = model_info["name"]

    def apply_template(
        prompt_messages,
        add_generation_prompt,
        template_tools=None,
        **template_kwargs,
    ):
        with utils.tokenizer_lock:
            return apply_chat_template(
                processor,
                model.config,
                prompt_messages,
                tools=template_tools,
                enable_thinking=thinking,
                add_generation_prompt=add_generation_prompt,
                **template_kwargs,
            )

    def encode_prompt(encoder_text):
        # Keep the textual image placeholder intact. stream_generate passes
        # this decoded prompt to the processor, which expands it exactly once
        # using the actual image's soft-token count.
        with utils.tokenizer_lock:
            return processor.tokenizer.encode(encoder_text)

    prompt_text = apply_template(
        messages,
        True,
        template_tools=tools,
        num_images=len(images or []),
    )
    all_tokens = encode_prompt(prompt_text)
    with utils.tokenizer_lock:
        base_tokens = processor.tokenizer.encode(
            apply_template(
                messages,
                False,
                template_tools=tools,
                num_images=len(images or []),
            ),
            add_special_tokens=False,
        )

    if len(messages) == 1 or messages[0]['role'] != 'system':
        return vlm_cache.make_prompt_cache(model.language_model), all_tokens, base_tokens

        # 1. Try the dynamic cache first (only if no images are involved)
    if not images:
        cache, unprocessed_tokens = dynamic_cache.fetch_nearest_cache(model_name, all_tokens)
        if cache is not None:
            logging.info("Cache Hit (dynamic)")
            return cache, unprocessed_tokens, base_tokens

        # 2. If the dynamic cache missed (or was bypassed for images), try the Static Registry
    matched = next((v for k, v in STATIC_CACHE_REGISTRY.items() if k in first_prompt), None)

    if matched is not None:
        cache_hash, factory_fn = matched
        cache = static_caches.get(cache_hash)

        if cache is None:
            logging.info("Cache Miss (static)")
            cache = await factory_fn(model_info, first_prompt, tools)
            static_caches[cache_hash] = cache
            task = asyncio.create_task(_save_static_caches())
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)
        else:
            logging.info("Cache Hit (static)")

        unprocessed_tokens = encode_prompt(
            apply_template(messages[1:], True, num_images=len(images or []))
        )
        return cache, unprocessed_tokens, base_tokens

    # 3. Fallbacks: OpenWebUI pinned cache or full dynamic rebuild
    if is_openwebui and tools:
        cache_signature = make_openwebui_cache_signature(first_prompt, tools)
        cache = static_caches.get('OPENWEBUI')
        if cache is None or static_cache_metadata.get('OPENWEBUI') != cache_signature:
            if cache is not None:
                logging.info("OpenWebUI cache invalidated (prompt or tools changed)")
            logging.info("Cache Miss (OpenWebUI)")
            cache = await create_openwebui_cache(model_info, first_prompt, tools, cache_signature)
        else:
            logging.info("Cache Hit (OpenWebUI)")
    else:
        logging.info("Cache Miss (dynamic/fallback)")
        cache = await _build_cache(model_info, first_prompt, tools, thinking=thinking)

    unprocessed_tokens = encode_prompt(
        apply_template(messages[1:], True, num_images=len(images or []))
    )

    return cache, unprocessed_tokens, base_tokens


def make_cache_key(model_name: str, messages: list) -> str:
    content = model_name + "".join(m["content"] for m in messages)
    return xxhash.xxh64(content.encode()).hexdigest()
    
_cache_io_lock = asyncio.Lock()


def save_vlm_prompt_cache(file_name, cache):
    """Persist an mlx-vlm prompt cache in safetensors format."""
    from mlx.utils import tree_flatten

    states = [c.state for c in cache]
    metadata = [c.meta_state for c in cache]
    arrays = dict(tree_flatten(states))
    info = dict(tree_flatten([metadata, [type(c).__name__ for c in cache]]))
    mx.save_safetensors(file_name, arrays, info)


def load_vlm_prompt_cache(file_name):
    """Restore a cache using cache classes from mlx-vlm itself."""
    from mlx.utils import tree_unflatten

    loaded = cast(
        tuple[dict[str, mx.array], dict[str, Any]],
        mx.load(file_name, return_metadata=True),
    )
    arrays, raw_metadata = loaded
    states = tree_unflatten(list(arrays.items()))
    metadata = tree_unflatten(list(raw_metadata.items()))
    cache_info, cache_classes = metadata
    return [
        getattr(vlm_cache, class_name).from_state(state, meta_state)
        for class_name, state, meta_state in zip(
            cache_classes, states, cache_info
        )
    ]

async def _save_static_caches():
    async with _cache_io_lock:
        future = inference_worker.submit(_save_caches)
        await asyncio.wrap_future(future)


def _save_caches():
    path: Path = Path(config.CACHE_PATH)
    path.mkdir(parents=True, exist_ok=True)

    # Clean up any existing Caches
    for f in path.glob('*.safetensors'):
        f.unlink()

    try:
        for key, cache in static_caches.items():
            file = path / f"{key}.safetensors"
            with utils.mlx_inference_lock:
                save_vlm_prompt_cache(str(file), cache)

        metadata_file = path / "cache_metadata.json"
        metadata_file.write_text(
            json.dumps(static_cache_metadata, sort_keys=True),
            encoding="utf-8",
        )
    except Exception as e:
        logging.warning(f"Cache save failed (non-critical): {e}")


async def _load_static_caches():
    async with _cache_io_lock:
        future = inference_worker.submit(_load_caches)
        await asyncio.wrap_future(future)
        #        await asyncio.to_thread(_load_caches)


def _load_caches():
    path = Path(config.CACHE_PATH)
    if path.exists():
        metadata_file = path / "cache_metadata.json"
        if metadata_file.exists():
            try:
                static_cache_metadata.update(json.loads(metadata_file.read_text(encoding="utf-8")))
            except Exception as e:
                logging.warning(f"Failed to load cache metadata: {e}")

        for f in path.glob("*.safetensors"):
            key = f.stem
            try:
                static_caches[key] = load_vlm_prompt_cache(f)
                logging.info(f"Loaded static cache: {key[:16]}...")  # truncate hash for log readability
            except Exception as e:
                logging.warning(f"Failed to load cache {key[:16]}...: {e}")


@dataclass
class LiveEntity:
    names: list[str]
    domain: str
    state: str
    areas: list[str] = field(default_factory=list)
    attributes: dict = field(default_factory=dict)
    device: str | None = None


async def get_rest_data() -> list[dict]:
    headers = {
        "Authorization": f"Bearer {config.HA_TOKEN}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{config.HA_URL}/api/states",
                headers=headers,
                timeout=10.0,
            )
            response.raise_for_status()
    except Exception as e:
        print(e)
        return []

    return response.json()


async def state_refresh_loop():
    """Runs forever, refreshing the entity state cache."""
    while True:
        try:
            await refresh_entity_states()
        except Exception as e:  # Never let the task die silently
            logging.error(f"HA state refresh failed: {e}", exc_info=True)

        await asyncio.sleep(20)


async def refresh_entity_states():
    entity_data = await get_rest_data()
    if entity_data is None:
        logging.warning("Unable to update entity data. No new data recieved.")
        return

    for entity in entity_data:
        entity_id = entity['entity_id']
        attrs = entity.get("attributes", {})

        entry = {
            "state": entity["state"],
            "friendly_name": attrs.get(
                "friendly_name",
                entity_id.split(".")[-1].replace("_", " ").title()
            ),
        }

        if "unit_of_measurement" in attrs:
            entry["unit_of_measurement"] = attrs["unit_of_measurement"]
        if "device_class" in attrs:
            entry["device_class"] = attrs["device_class"]

        # Optional: last_changed
        if "last_changed" in entity and entity["last_changed"] != "unknown":
            entry["last_changed"] = entity["last_changed"]

        state_cache[entity_id] = entry


@cached(ttl=21600)  # six hours
async def get_entity_ids() -> dict[str,str]:
    # Get more information on the entities from the REST api
    response = await get_rest_data()

    friendly_to_id: dict[str, str] = {
        s["attributes"].get("friendly_name", "").lower(): s["entity_id"]
        for s in response
    }
    return friendly_to_id


@cached(ttl=86400)  # 24 hours
async def get_live_context() -> list[LiveEntity]:
    # If this throws an error, check if home assistant just changed something with the MCP naming conventions.
    result = await mcp_client.MCP_CLIENT.call_tool('homeassistant_homeassistant__GetLiveContext')

    if not result.content or not isinstance(result.content[0], TextContent):
        raise ValueError("Expected a text response from Home Assistant")

    text = result.content[0].text
    if result.is_error:
        raise RuntimeError(f"Home Assistant MCP error for GetLiveContext: {text}")
    if not text or not text.strip():
        raise ValueError("Home Assistant MCP returned an empty response for GetLiveContext")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Home Assistant MCP returned non-JSON for GetLiveContext: {text[:200]!r}"
        ) from e
    exposed_entities: str = payload["result"]
    exposed_entities = re.sub(r"^Live Context:.*?\n", "", exposed_entities, flags=re.DOTALL).strip()

    entities: list[LiveEntity] = []
    current: dict | None = None

    for line in exposed_entities.splitlines():
        # Top-level entity block (starts with "- names:")
        if line.startswith("- names:"):
            if current:
                entities.append(_build_entity(current))
            names_raw = line.removeprefix("- names:").strip()
            current = {"names": names_raw, "attributes": {}}

        elif current is None:
            continue

        elif m := re.match(r"^\s{2}(\w+):\s*(.*)", line):
            key, val = m.group(1), m.group(2).strip().strip("'")
            if key != "attributes":
                current[key] = val

        elif m := re.match(r"^\s{4}(\w+):\s*(.*)", line):
            attr_key, attr_val = m.group(1), m.group(2).strip().strip("'")
            current["attributes"][attr_key] = attr_val or None

    if current:
        entities.append(_build_entity(current))

    return entities


def _build_entity(raw: dict) -> LiveEntity:
    names = [n.strip() for n in raw["names"].split(",")]
    areas = [a.strip() for a in raw.get("areas", "").split(",")] if raw.get("areas") else []
    return LiveEntity(
        names=names,
        domain=raw.get("domain", ""),
        state=raw.get("state", ""),
        areas=areas,
        attributes=raw.get("attributes", {}),
        device=raw.get("device"),
    )


def match_entity_id(
    names: list[str],
    entity_ids: dict[str, str],
    device_name: str | None = None,
) -> str | None:
    """Match a live context entity's names to an entity_id from the REST API.

    Home Assistant 2026.11 composes friendly_name as ``deviceName + " " + entityName``
    (e.g., "Chillguard Outside Temperature"), while the MCP GetLiveContext reports only
    the entity name (e.g., "Outside Temperature").  This function tries a cascade of
    strategies to find the correct entity_id.

    Args:
        names: List of display names from the MCP live context (e.g.,
               ["Outside Temperature", "Back Yard Temperature"]).
        entity_ids: Mapping of lowercased friendly_name → entity_id from the REST API.
        device_name: Optional device name from the MCP live context (e.g., "Chillguard").
                     When provided, enables a device-prefix match strategy.

    Returns:
        The matched entity_id, or ``None`` if no strategy succeeded.

    Matching strategies (in priority order):
        1. **Exact match** — MCP name equals friendly_name (case-insensitive).
        2. **Device prefix match** (if device_name provided) — friendly_name starts with
           ``deviceName + " " + MCP name``.
        3. **Suffix match** — friendly_name ends with ``" " + MCP name``, handling the
           HA 2026.11 ``deviceName + " " + entityName`` pattern.
        4. **Substring fallback** — MCP name is contained anywhere in the friendly_name,
           for legacy or non-standard naming.
    """
    for name in names:
        name_lower = name.lower()

        # 1. Exact match
        if entity_id := entity_ids.get(name_lower):
            return entity_id

        # 2. Device prefix match (most precise for HA 2026.11)
        if device_name is not None:
            device_prefix = (device_name + " " + name).lower()
            if entity_id := entity_ids.get(device_prefix):
                return entity_id

        # 3. Suffix match — friendly_name ends with the MCP name
        candidates = [
            (fn, eid)
            for fn, eid in entity_ids.items()
            if fn.endswith(" " + name_lower)
        ]
        if candidates:
            candidates.sort(key=lambda x: len(x[0]))
            return candidates[0][1]

        # 4. Last resort: generic substring match
        candidates = [
            (fn, eid)
            for fn, eid in entity_ids.items()
            if name_lower in fn
        ]
        if candidates:
            candidates.sort(key=lambda x: len(x[0]))
            return candidates[0][1]

    return None


async def cache_refresh_loop():
    from . import speak_queue
    # When starting this loop, first load any disk saved caches
    logging.info("Loading static caches from disk")
    await _load_static_caches()

    # (re) create the bedtime cache
    await create_bedtime_cache()

    # Create the Home Assistant cache if it wasn't loaded
    if not 'HA' in static_caches:
        ha_cache = await create_ha_cache()
        static_caches['HA'] = ha_cache
        await _save_static_caches()
    else:
        if speak_queue is not None:
            speak_queue.put_nowait("UPDATE")

    TARGET_TIME = datetime.time(0, 30)  # 12:30 AM
    while True:
        now = datetime.datetime.now()
        target = datetime.datetime.combine(now.date(), TARGET_TIME)

        if target <= now:
            target += datetime.timedelta(days=1)  # roll to tomorrow

        seconds_until = (target - now).total_seconds()

        await asyncio.sleep(seconds_until)
        try:
            async with utils.cache_lock:
                # Delete the old first to free memory
                if 'HA' in static_caches:
                    del static_caches['HA']
                # mx.clear_cache()
                # gc.collect()

                cache = await create_ha_cache()
                static_caches['HA'] = cache
            logging.info("HA prompt cache successfully updated")
            await _save_static_caches()

        except Exception as e:  # Never let the task die silently
            logging.error(f"HA cache refresh failed: {e}", exc_info=True)


async def refresh_apple_music_caches():
    """Proactively refresh Apple Music library and playlist caches."""
    try:
        await asyncio.to_thread(apple_music.refresh_library_cache)
    except Exception as e:
        logging.error(f"Apple Music library cache refresh failed: {e}", exc_info=True)

    try:
        await asyncio.to_thread(apple_music.refresh_playlist_cache)
    except Exception as e:
        logging.error(f"Apple Music playlist cache refresh failed: {e}", exc_info=True)


async def apple_music_cache_refresh_loop():
    """Background task that proactively refreshes Apple Music library and playlist caches."""
    while True:
        await refresh_apple_music_caches()
        await asyncio.sleep(config.APPLE_MUSIC_REFRESH_INTERVAL)


async def refresh_local_weather_cache() -> bool:
    """Proactively refresh the local NWS weather forecast cache."""
    try:
        await weather.refresh_local_weather()
        return True
    except Exception as e:
        logging.error(f"Local weather cache refresh failed: {e}", exc_info=True)
        return False


async def local_weather_cache_refresh_loop():
    """Background task that primes local weather on startup and refreshes after NWS Expires."""
    retry_delay = 120.0
    while True:
        succeeded = await refresh_local_weather_cache()
        next_refresh = weather.seconds_until_next_local_refresh()
        sleep_seconds = next_refresh if succeeded else min(retry_delay, next_refresh)
        logging.info(f"Next local weather cache refresh in {sleep_seconds / 60:.1f} min")
        await asyncio.sleep(sleep_seconds)


async def refresh_cache_background():
    try:
        cache = await create_ha_cache()
        static_caches['HA'] = cache
        await _save_static_caches()
        logging.info("Background HA prompt cache refresh succeeded")
    except Exception as e:
        logging.error(f"Background HA cache refresh failed: {e}", exc_info=True)


async def _morning_cache_factory(*_args, **_kwargs):
    return await create_morning_cache("")


async def create_morning_cache(news_prompt=""):
    logging.info("Creating morning cache")
    t0 = time.time()
    system_prompt = (Path(__file__).parent / "Prompts" / "morning_system.txt").read_text()
    model_info = utils.loaded_models[config.MAIN_MODEL]
    cache = await _build_cache(model_info, system_prompt, None, news_prompt)
    static_caches['MORNING'] = cache
    await _save_static_caches()
    logging.info(f"Created morning cache in {time.time() - t0}")
    return cache


async def create_bedtime_cache(*_args, **_kwargs):
    logging.info(f"Creating bedtime cache")
    t0 = time.time()
    system_prompt = (Path(__file__).parent / "Prompts" / "bedtime_system.txt").read_text()
    model_info = utils.loaded_models[config.MAIN_MODEL]
    cache = await _build_cache(model_info, system_prompt, None)
    static_caches['BEDTIME'] = cache
    await _save_static_caches()
    logging.info(f"Created bedtime cache in {time.time() - t0}")
    return cache


async def create_ha_cache(*_args, **_kwargs):
    from . import speak_queue

    logging.info(f"Creating new Home Assistant cache")
    t0 = time.time()
    model_info = utils.loaded_models[config.MAIN_MODEL]

    # Use the pre-computed standard tools list (MCP + local tools)
    tools = mcp_client.merge_local_tools(None)

    live_context = await get_live_context()
    entity_ids = await get_entity_ids()

    lines: list[str] = []

    for entity in live_context:
        matched_entity_id = match_entity_id(entity.names, entity_ids, entity.device)
        if matched_entity_id is not None:
            # Split primary name/area from aliases so the model passes a single value to HA intent tools
            entry = [f"- name: {entity.names[0]}"]
            if len(entity.names) > 1:
                entry.append(f"  aliases: {', '.join(entity.names[1:])}")
            entry.extend([
                f"  domain: {entity.domain}",
                f"  entity_id: {matched_entity_id}",
            ])
            if entity.areas:
                entry.append(f"  area: {entity.areas[0]}")
                if len(entity.areas) > 1:
                    entry.append(f"  area_aliases: {', '.join(entity.areas[1:])}")
            lines.append("\n".join(entry))

    entities = "\n".join(lines)
    system_prompt = (Path(__file__).parent / "Prompts" / "HA_system.txt").read_text()
    system_prompt += f"\n{entities}"
    date_string = f"The current date is\
    {time.strftime('%A, %B %-d, %Y')}\n"
    system_prompt = date_string + system_prompt

    cache = await _build_cache(model_info, system_prompt, tools)

    logging.info(f"Created and populated HA cache in {time.time() - t0}s")
    if speak_queue is not None:
        speak_queue.put_nowait("UPDATE")

    return cache


async def _build_cache(model_info:dict, system_prompt:str, tools:list|None, user_prompt:str="", images:list|None=None, thinking:bool=False):
    model = model_info['model']
    processor = utils.get_request_processor(model_info)  # Use request-side processor

    user_content = []
    if images is not None:
        user_content.append({"type": "image"})
    if user_prompt:
        user_content.append({"type": "text", "text": user_prompt})

    prefix_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]

    with utils.tokenizer_lock:
        prefix_str = apply_chat_template(
            processor,
            model.config,
            prefix_messages,
            tools=tools,
            enable_thinking=thinking,
            add_generation_prompt=True
        )

    if images is not None:
        # Assumes images is a PIL Image or list of PIL Images
        with utils.tokenizer_lock:
            inputs = processor(text=[prefix_str], images=images, return_tensors="np")
        prefix_tokens = inputs["input_ids"][0]
        pixel_values = mx.array(inputs["pixel_values"])
    else:
        with utils.tokenizer_lock:
            prefix_tokens = processor.tokenizer.encode(prefix_str)
        pixel_values = None

    def _populate_cache(worker_model, worker_tokens, worker_pixels):
        worker_cache = vlm_cache.make_prompt_cache(model.language_model)

        with utils.mlx_inference_lock:
            output = worker_model(
                input_ids=mx.array([worker_tokens]),
                pixel_values=worker_pixels,
                cache=worker_cache
            )
            mx.eval(output.logits)
        return worker_cache

    future = inference_worker.submit(_populate_cache, model, prefix_tokens, pixel_values)
    cache = await asyncio.wrap_future(future)

    logging.info(f"Prefix tokens: {len(prefix_tokens)}")

    return cache


async def create_openwebui_cache(model_info, system_prompt, tools, cache_signature=None):
    logging.info(f"Creating OpenWebUI cache")
    t0=time.time()
    cache = await _build_cache(model_info,system_prompt, tools=tools)
    static_caches['OPENWEBUI'] = cache
    static_cache_metadata['OPENWEBUI'] = cache_signature or make_openwebui_cache_signature(
        system_prompt, tools
    )
    await _save_static_caches()
    logging.info(f"Created OpenWebUI cache in {time.time()-t0:.2f} seconds")
    return cache

# Registry entry: marker string → (cache_key, factory_fn)
# factory_fn signature: (model_info, messages, tools) → cache
STATIC_CACHE_REGISTRY: dict[str, tuple[str, Callable]] = {
    HA_MARKER: ("HA", create_ha_cache),
    MORNING_MARKER: ("MORNING", _morning_cache_factory),
    BEDTIME_MARKER: ("BEDTIME", create_bedtime_cache),
#    OPENWEBUI_MARKER: ("OPENWEBUI", create_openwebui_cache)
}
