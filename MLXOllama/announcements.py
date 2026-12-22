"""Persona selection and prompt composition for /announce."""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import random
import threading
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = BASE_DIR / "Prompts"
CACHE_DIR = BASE_DIR / "Cache"

ANNOUNCE_SYSTEM_PROMPT_PATH = PROMPTS_DIR / "announce_system.txt"
ANNOUNCE_PERSONAS_PATH = PROMPTS_DIR / "announce_personas.json"
ANNOUNCE_BAG_PATH = CACHE_DIR / "announce_bag.json"

DEFAULT_VOICE = "af_sarah"
DEFAULT_SPEED = 1.1
DEFAULT_SOUND = "default"

_bag_lock = threading.Lock()


def load_personas(path: Path | None = None) -> list[dict[str, Any]]:
    target = ANNOUNCE_PERSONAS_PATH if path is None else Path(path)
    personas = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(personas, list) or not personas:
        raise KeyError(f"Announcement personas file must contain a non-empty list: {target}")
    return personas


def _load_bag(path: Path) -> tuple[list[str], str | None]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        remaining = raw.get("remaining", [])
        last = raw.get("last")
        if isinstance(remaining, list) and all(isinstance(n, str) for n in remaining):
            return remaining, last if isinstance(last, str) else None
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    return [], None


def _save_bag(remaining: list[str], last: str | None, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"remaining": remaining, "last": last}), encoding="utf-8")
    except OSError as exc:
        logging.warning("Failed to save announcement shuffle bag to %s: %s", path, exc)


def pick_persona(
    requested_name: Any = None,
    *,
    personas: list[dict[str, Any]] | None = None,
    bag_path: Path | None = None,
) -> dict[str, Any]:
    """Return the named persona, or draw the next one from a persisted shuffle bag."""
    if personas is None:
        personas = load_personas()

    by_name = {p["name"]: p for p in personas}
    by_lower = {name.lower(): p for name, p in by_name.items()}
    target_bag = ANNOUNCE_BAG_PATH if bag_path is None else Path(bag_path)

    with _bag_lock:
        remaining, last = _load_bag(target_bag)

        if requested_name is not None:
            if not isinstance(requested_name, str):
                raise ValueError("persona must be a string")
            cleaned = requested_name.strip()
            if cleaned:
                chosen = by_lower.get(cleaned.lower())
                if chosen is None:
                    valid = ", ".join(by_name)
                    raise ValueError(f"Unknown persona {cleaned!r}. Available personas: {valid}")
                remaining = [n for n in remaining if n in by_name and n != chosen["name"]]
                _save_bag(remaining, chosen["name"], target_bag)
                return chosen

        remaining = [n for n in remaining if n in by_name]
        if not remaining:
            remaining = list(by_name)
            random.shuffle(remaining)
            if len(remaining) > 1 and remaining[0] == last:
                remaining[0], remaining[-1] = remaining[-1], remaining[0]

        chosen_name = remaining.pop(0)
        _save_bag(remaining, chosen_name, target_bag)
        return by_name[chosen_name]


def build_announcement(data: dict[str, Any]) -> dict[str, Any]:
    """Resolve persona, system prompt, voice, speed, and sound for an announcement."""
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is required")

    requested_persona = data.get("persona")
    chosen = pick_persona(requested_persona)
    template = ANNOUNCE_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    system = template.format(
        persona=chosen["persona"],
        current_date_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    persona_name = chosen["name"]
    voice = chosen.get("voice", DEFAULT_VOICE)
    speed = float(chosen.get("speed", DEFAULT_SPEED))
    sound = chosen.get("sound", DEFAULT_SOUND)
    if isinstance(sound, str):
        sound = sound.strip()
        if not sound or sound.lower() == "none":
            sound = None

    cleaned_prompt = prompt.strip()
    selection = (
        "requested"
        if isinstance(requested_persona, str) and requested_persona.strip()
        else "random"
    )
    logging.info(
        "Announce: selected persona=%s (%s) voice=%s speed=%s sound=%s prompt=%r",
        persona_name,
        selection,
        voice,
        speed,
        sound,
        cleaned_prompt,
    )
    return {
        "system": system,
        "prompt": cleaned_prompt,
        "persona": persona_name,
        "voice": voice,
        "speed": speed,
        "sound": sound,
    }
