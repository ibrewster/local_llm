import asyncio
import json
import logging
import multiprocessing

from pathlib import Path

import quart
import sounddevice as sd
import soundfile as sf

from . import (
    announcements,
    app,
    apple_music,
    cache_utils,
    config,
    mcp_client,
    speak_queue,
    tts_queue,
    utils,
    weather,
    worker,
)
from .common import images_from_messages, message_text, read_chat_request
assert app is not None #because we couldn't be here if it was


@app.route("/airplay_devices/<path:device_id>/volume", methods=["PUT"])
async def set_airplay_device_volume(device_id: str):
    """Set an AirPlay output's volume (0-100), compatible with apple-music-custom."""
    raw_level = None
    form = await quart.request.form
    if "level" in form:
        raw_level = form.get("level")
    else:
        data = await quart.request.get_json(silent=True)
        if isinstance(data, dict):
            raw_level = data.get("level")

    if raw_level is None or isinstance(raw_level, (bool, float)):
        return quart.jsonify({"error": "level must be an integer from 0 to 100"}), 400
    try:
        level = int(raw_level)
    except (TypeError, ValueError):
        return quart.jsonify({"error": "level must be an integer from 0 to 100"}), 400
    if not 0 <= level <= 100:
        return quart.jsonify({"error": "level must be an integer from 0 to 100"}), 400

    try:
        device = await asyncio.to_thread(
            apple_music.set_airplay_device_volume, device_id, level
        )
    except ValueError as exc:
        return quart.jsonify({"error": str(exc)}), 400
    except apple_music.MusicNotFoundError as exc:
        return quart.jsonify({"error": str(exc)}), 404
    except apple_music.MusicError as exc:
        app.logger.error(f"Failed to set AirPlay volume for {device_id!r}: {exc}")
        return quart.jsonify({"error": str(exc)}), 500

    return quart.jsonify(device), 200


@app.route("/speak", methods=["POST"])
async def speak_direct():
    """Send text and/or a sound directly to TTS, bypassing the LLM."""
    data = await quart.request.get_json() or {}
    text = data.get("text")
    has_text = isinstance(text, str) and bool(text.strip())

    sound_provided = "sound" in data
    sound = data["sound"] if sound_provided else "default"
    if isinstance(sound, str):
        sound = sound.strip()
        if not sound or sound.lower() == "none":
            sound = None
    elif sound is not None:
        return quart.jsonify({"error": "sound must be a string or null"}), 400

    if not has_text and not (sound_provided and sound):
        return quart.jsonify({"error": "text or sound is required"}), 400

    msg: dict = {}
    if sound:
        msg["sound"] = sound
    if has_text:
        speed = float(data.get("speed") or 0.8)
        voice = data.get("voice") or "am_liam"
        msg["text"] = text.strip()
        msg["speed"] = speed
        msg["voice"] = voice

    tts_queue.put(msg)
    tts_queue.put("__FLUSH__")

    return quart.jsonify({"status": "speaking"}), 202


@app.route("/playGoodnight", methods=["POST"])
async def goodnight():
    app.add_background_task(play_goodnight)
    return quart.jsonify({"status": "playing", "message": "Sweet dreams..."}), 202

def play_goodnight():
    app.logger.info("Playback Started")
    goodnight_file = Path(__file__).parent / "GenOut/goodnight/goodnight.wav"
    device = sd.query_devices('BlackHole 2ch')
    
    data, samplerate = sf.read(str(goodnight_file), dtype='float32')
    app.logger.info(f"🎵 Playing on device: {device['name'] if device is not None else 'system default'}")
    
    sd.play(data, samplerate, device=device['index'], latency='low')
    sd.wait()
    
    app.logger.info("Playback finished")
    
@app.route('/generate', methods = ['POST'])
async def generate_response():
    payload = await quart.request.json
    prompt = payload['prompt']
    system = payload.get("system", "")
    speed = payload.get("speed", 1.1)
    voice = payload.get("voice", "af_sarah")
    sound = payload["sound"] if "sound" in payload else "default"
    speak_queue.put((system, prompt, speed, voice, sound))
    return "Accepted", 202


@app.route("/announce", methods=["POST"])
async def announce():
    """Generate and speak a persona-styled announcement from raw announcement content."""
    data = await quart.request.get_json(silent=True)
    if not isinstance(data, dict):
        app.logger.warning("/announce rejected: JSON object body is required")
        return quart.jsonify({"error": "JSON object body is required"}), 400

    try:
        result = announcements.build_announcement(data)
    except ValueError as exc:
        app.logger.warning("/announce rejected: %s", exc)
        return quart.jsonify({"error": str(exc)}), 400
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        app.logger.error(f"Failed to load announcement configuration: {exc}")
        return quart.jsonify({"error": "announcement configuration unavailable"}), 500

    speak_queue.put((result["system"], result["prompt"], result["speed"], result["voice"], result["sound"]))
    return quart.jsonify({
        "status": "accepted",
        "persona": result["persona"],
        "voice": result["voice"],
        "speed": result["speed"],
        "sound": result["sound"],
    }), 202

@app.route('/generate/cache_news', methods=['POST'])
async def cache_news():
    payload = await quart.request.json
    news = payload['news']
    app.add_background_task(cache_utils.create_morning_cache, news)
    return "Accepted", 202

@app.route("/api/version")
async def api_version():
    return quart.jsonify({"version": config.OLLAMA_VERSION})

@app.route("/api/tags")
async def api_tags():
    models = [utils.base_model_entry(info) for info in utils.loaded_models.values()]
    models.append(utils.embed_model_entry())
    return quart.jsonify({"models": models})


@app.route("/api/show", methods=["POST"])
async def api_show():
    data = await quart.request.get_json() or {}
    name = data.get("name", config.QUICK_MODEL)

    if name == utils.EMBED_MODEL_NAME or name.lower() == utils.EMBED_MODEL_NAME.lower():
        return quart.jsonify({
            "modelfile": f"FROM sentence-transformers/{utils.EMBED_MODEL_NAME}",
            "parameters": "",
            "template": "",
            "details": utils.embed_model_entry()["details"],
            "model_info": {
                "general.architecture": "bert",
                "general.parameter_count": 22713216,
                "bert.context_length": 256,
                "bert.embedding_length": 384,
                "bert.block_count": 6,
                "bert.attention.head_count": 12,
            },
            "capabilities": ["embedding"],
        })

    if name not in utils.loaded_models:
        return quart.jsonify({"error": f"model '{name}' not found"}), 404
    
    model_info = utils.loaded_models[name]
    model_config = model_info['config']
    
    return quart.jsonify({
        "modelfile": f"FROM {model_info['repo_id']}",
        "parameters": f"num_predict {model_config.get('max_position_embeddings', 2048)}\ntemperature 0.7",
        "template": utils.get_request_processor(model_info).tokenizer.chat_template,
        "details": utils.model_details(model_info['name']),
        "model_info": {
            "general.architecture": model_config.get("model_type"),
            "general.parameter_count": model_config.get("num_parameters"),
            "qwen2.context_length": model_config.get("max_position_embeddings"),
            "qwen2.embedding_length": model_config.get("hidden_size"),
            "qwen2.block_count": model_config.get("num_hidden_layers"),
            "qwen2.attention.head_count": model_config.get("num_attention_heads"),
            "qwen2.attention.head_count_kv": model_config.get("num_key_value_heads"),
        },
        "capabilities": ["completion", "vision", "tools"],
    })

@app.route("/api/ps")
async def api_ps():
    """Report the loaded model as 'running'."""
    entries = []
    for model_info in utils.loaded_models.values():
        entry = utils.base_model_entry(model_info)
        entry.update({
            "expires_at": "2099-12-31T00:00:00Z", 
            "size_vram": model_info['size_vram'],
        })
        entries.append(entry)
        
    embed_entry = utils.embed_model_entry()
    embed_entry.update({
        "expires_at": "2099-12-31T00:00:00Z",
        "size_vram": 0,
    })
    entries.append(embed_entry)

    return quart.jsonify({"models": entries})

@app.route("/api/blobs/<digest>", methods=["HEAD"])
async def blob_check(_digest):
    return quart.Response(status=200)

@app.route("/api/generate", methods=["POST"])
async def api_generate():
    data = await quart.request.get_json()
    model_name = data.get("model", config.QUICK_MODEL)
    prompt = data.get("prompt", "")
    options = utils.parse_options(data.get("options", {}))
    stream = data.get("stream", True)
    context = data.get("context", [])
    
    conv_key = hash(tuple(context)) if context else -1
    prompt = {"role": "user", "content": prompt}
    msg_history = utils.conversation_store.pop(conv_key, [])
    if not context:
        if system := data.get("system"):
            msg_history.append({"role": "system", "content": system})
    
    msg_history.append(prompt)    
 
    model_info = utils.loaded_models[model_name]

    if stream:
        response = quart.Response(
            worker.generate_stream(
                stream,
                model_info,
                msg_history,
                options,
                is_gen=True
                ),
            mimetype="application/x-ndjson"
        )
        response.timeout = None
        return response
    
    else:
        # just collect the last yielded completion object
        final_chunk = None
        async for chunk_json in worker.generate_stream(
            stream,
            model_info,
            msg_history,
            options,
            is_gen=True
        ):
            final_chunk = json.loads(chunk_json)

        if final_chunk is None:
            # Handle the empty stream scenario appropriately for your frontend
            return quart.jsonify({"error": "No response generated by the model"}), 500
        return quart.jsonify(final_chunk)
    
@app.route("/api/chat", methods=["POST"])
async def api_chat():
    try:
        data, uploaded_images = await read_chat_request()
        messages = data.get("messages", [])
        images = uploaded_images + images_from_messages(messages)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        return quart.jsonify({"error": str(exc)}), 400

    model_name = data.get("model", config.QUICK_MODEL)
    options = utils.parse_options(data.get("options", {}))
    options.setdefault("xtc_probability", 0.0)
    stream = data.get("stream", True)
    tools = data.get("tools") or None
    think = data.get("think", False)

    include_local = quart.request.headers.get("X-Include-Local-Tools", "false").lower() == "true"
    if include_local:
        tools = mcp_client.merge_local_tools(tools)

    model_info = utils.loaded_models[model_name]
    
    last_message = message_text(messages[-1].get('content', '')).strip() if messages and messages[-1].get('role') == 'user' else ''

    if last_message == 'refresh cache':
        asyncio.create_task(cache_utils.refresh_cache_background())
        final_payload =  {
            "model": model_info['name'],
            "created_at": utils.now_iso(), 
            "message": {
                "role": "assistant",
                "content": "Aye captian, cache refresh initiated."
            },
            "done": True,
            "done_reason": "stop",
            "finish_reason": "stop",
            "total_duration": 500000000,
            "load_duration": 100000000,
            "prompt_eval_count": 10,
            "prompt_eval_duration": 200000000,
            "eval_count": 25,
            "eval_duration": 200000000,
            "usage": {  # Add this dict
                "prompt_tokens": 10,
                "completion_tokens": 25,
                "total_tokens": 35
            }                    
        }
        
        if not stream:
            return quart.Response(
                json.dumps(final_payload),
                content_type='application/json'
            )
        
        # Streaming mode: emit newline-delimited JSON
        async def generate():
            # Optional: emit intermediate chunk(s) with done=False
            chunk = {
                "model": model_name,
                "created_at": utils.now_iso(),
                "message": {"role": "assistant", "content": "Aye captain, cache refresh initiated."},
                "done": False,
            }
            yield json.dumps(chunk) + "\n"
        
            final_payload['message']['content'] = ''
            # Final chunk with done=True and stats
            yield json.dumps(final_payload) + "\n"
            
        return quart.Response(generate(), content_type='application/x-ndjson')
        
    if stream:
        response = quart.Response(
            worker.generate_stream(
                stream,
                model_info,
                messages,
                options,
                tools=tools,
                think=think,
                images=images,
            ), 
            mimetype="application/x-ndjson",
        )
        response.timeout = None
        return response
    else:
        # just collect the last yielded completion object
        final_chunk=None
        async for chunk_json in worker.generate_stream(
            stream,
            model_info,
            messages,
            options,
            tools=tools,
            think=think,
            images=images,
        ):
            final_chunk = json.loads(chunk_json)

        if final_chunk is None:
            # Handle the empty stream scenario appropriately for your frontend
            return quart.jsonify({"error": "No response generated by the model"}), 500

        return quart.jsonify(final_chunk)
        
        
@app.route("/api/push", methods=["POST"])
async def api_push():
    return quart.jsonify({"error": "push not supported"}), 501


@app.route("/api/create", methods=["POST"])
async def api_create():
    return quart.jsonify({"error": "create not supported"}), 501


@app.route("/api/copy", methods=["POST"])
async def api_copy():
    return quart.jsonify({"error": "copy not supported"}), 501


@app.route("/api/delete", methods=["DELETE"])
async def api_delete():
    return quart.jsonify({"error": "delete not supported"}), 501

@app.route("/api/pull", methods=["POST"])
async def api_pull():
    """HA won't use this, but other clients might. Return a fake success."""
    # data = await quart.request.get_json()
    async def pull_stream():
        yield json.dumps({"status": "pulling manifest"}) + "\n"
        yield json.dumps({"status": "success"}) + "\n"
    return quart.Response(pull_stream(), mimetype="application/x-ndjson")


@app.route("/api/embeddings", methods=["POST"])
async def api_embeddings():
    data = await quart.request.get_json() or {}
    inputs = utils.extract_embed_inputs(data)
    if not inputs:
        return quart.jsonify({"error": "prompt is required"}), 400

    vectors = await asyncio.to_thread(utils.embed_model.encode, inputs)
    vectors_list = vectors.tolist()

    return quart.jsonify({
        "embedding": vectors_list[0] if vectors_list else []
    }), 200


@app.route("/api/embed", methods=["POST"])
async def api_embed():
    data = await quart.request.get_json() or {}
    inputs = utils.extract_embed_inputs(data)
    if not inputs:
        return quart.jsonify({"error": "input is required"}), 400

    model_name = data.get("model", utils.EMBED_MODEL_NAME)
    vectors = await asyncio.to_thread(utils.embed_model.encode, inputs)
    vectors_list = vectors.tolist()

    return quart.jsonify({
        "model": model_name,
        "embeddings": vectors_list,
        "total_duration": 0,
        "load_duration": 0,
        "prompt_eval_count": 0
    }), 200
        
_whisper_process: multiprocessing.Process | None = None

# Run wyoming STT as a service
@app.before_serving
async def startup():
    global _whisper_process
    
    await mcp_client.MCP_CLIENT.get_client() # ensures it is connected.
    
    # Prime the MCP tools list immediately, then start background refresh
    mcp_client.STANDARD_MCP_TOOLS = await mcp_client.build_standard_mcp_tools()
    logging.info(f"Loaded {len(mcp_client.STANDARD_MCP_TOOLS)} standard MCP tools")
    
    asyncio.create_task(
        mcp_client.mcp_tools_refresh_loop(),
        name="MCP_Tools_Refresh"
    )
    
    asyncio.create_task(
        cache_utils.cache_refresh_loop(),
        name="HA_Cache_Refresh"
    )
    
    asyncio.create_task(
        cache_utils.state_refresh_loop(),
        name="HA_State_refresh"
    )
    
    asyncio.create_task(
        cache_utils.apple_music_cache_refresh_loop(),
        name="Apple_Music_Cache_Refresh"
    )

    asyncio.create_task(
        cache_utils.local_weather_cache_refresh_loop(),
        name="Local_Weather_Cache_Refresh"
    )

    logging.info("Started HA cache background refresh task")

@app.after_serving
async def shutdown():
    """Triggered once when the server stops."""
    await weather.close_http_client()
    await mcp_client.MCP_CLIENT.close()


# Import after this module has finished defining the Ollama routes so the
# OpenAI adapter can register its routes without changing the Ollama path.
from . import openai  # noqa: E402,F401
