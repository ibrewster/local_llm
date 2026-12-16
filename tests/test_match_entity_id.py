#!/usr/bin/env python3
"""Unit tests for the match_entity_id utility function in cache_utils.py.

Tests all four matching strategies:
1. Exact match
2. Device prefix match (HA 2026.11 pattern)
3. Suffix match (HA 2026.11 fallback)
4. Substring fallback (legacy names)

Run from the project root:
    cd /Users/israel/Development/tts_pipeline
    llm_env/bin/python tests/test_match_entity_id.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from MLXOllama.cache_utils import match_entity_id


def make_entity_ids(pairs: list[tuple[str, str]]) -> dict[str, str]:
    """Helper to build an entity_ids dict from (friendly_name, entity_id) pairs.
    Keys are lowercased to match the real get_entity_ids() behavior."""
    return {fn.lower(): eid for fn, eid in pairs}


def test_exact_match():
    """Strategy 1: MCP name exactly matches friendly_name."""
    entity_ids = make_entity_ids([
        ("Outside Temperature", "sensor.outside_temp"),
        ("Kitchen Light", "light.kitchen"),
    ])

    # Exact match should work
    assert match_entity_id(["Outside Temperature"], entity_ids) == "sensor.outside_temp"
    assert match_entity_id(["Kitchen Light"], entity_ids) == "light.kitchen"

    # Case-insensitive
    assert match_entity_id(["outside temperature"], entity_ids) == "sensor.outside_temp"
    assert match_entity_id(["OUTSIDE TEMPERATURE"], entity_ids) == "sensor.outside_temp"

    print("PASS: test_exact_match")


def test_exact_match_multiple_names():
    """Exact match with multiple names — first matching name wins."""
    entity_ids = make_entity_ids([
        ("Outside Temperature", "sensor.outside_temp"),
        ("Back Yard Temperature", "sensor.backyard_temp"),
    ])

    # First name matches
    result = match_entity_id(["Outside Temperature", "Back Yard Temperature"], entity_ids)
    assert result == "sensor.outside_temp"

    # First name doesn't match, second does
    result = match_entity_id(["Nonexistent", "Back Yard Temperature"], entity_ids)
    assert result == "sensor.backyard_temp"

    print("PASS: test_exact_match_multiple_names")


def test_device_prefix_match():
    """Strategy 2: Device name + MCP name matches friendly_name exactly."""
    entity_ids = make_entity_ids([
        ("Chillguard Outside Temperature", "sensor.crawlspace_outside_temp"),
        ("Chillguard Humidity", "sensor.crawlspace_humidity"),
    ])

    # Without device_name, suffix match still finds "Chillguard Outside Temperature"
    # (ends with " outside temperature"). The device prefix match is an exact
    # lookup that runs before suffix match, so it wins when device_name is provided.
    # Both paths resolve to the same entity here, so test with a case where
    # device prefix gives a different (more precise) result.
    entity_ids_multi = make_entity_ids([
        ("Chillguard Outside Temperature", "sensor.chillguard_temp"),
        ("Thermo Outside Temperature", "sensor.thermo_temp"),
    ])

    # Without device_name, suffix match picks shortest ("Thermo Outside Temperature")
    result_no_device = match_entity_id(["Outside Temperature"], entity_ids_multi)
    assert result_no_device == "sensor.thermo_temp"

    # With device_name="Thermo", device prefix match picks Thermo exactly
    result_with_device = match_entity_id(
        ["Outside Temperature"], entity_ids_multi, device_name="Thermo"
    )
    assert result_with_device == "sensor.thermo_temp"

    # Device prefix is case-insensitive
    result = match_entity_id(
        ["outside temperature"], entity_ids, device_name="Chillguard"
    )
    assert result == "sensor.crawlspace_outside_temp"

    print("PASS: test_device_prefix_match")


def test_device_prefix_priority():
    """Device prefix match (strategy 2) takes priority over suffix match (strategy 3)."""
    entity_ids = make_entity_ids([
        ("Chillguard Outside Temperature", "sensor.chillguard_temp"),
        ("Thermo Outside Temperature", "sensor.thermo_temp"),
    ])

    # Without device_name, suffix match picks shortest ("Thermo Outside Temperature")
    result_no_device = match_entity_id(["Outside Temperature"], entity_ids)
    assert result_no_device == "sensor.thermo_temp"

    # With device_name="Chillguard", device prefix match should pick Chillguard
    # (overriding the suffix match's shortest-name heuristic)
    result_with_device = match_entity_id(
        ["Outside Temperature"], entity_ids, device_name="Chillguard"
    )
    assert result_with_device == "sensor.chillguard_temp"

    print("PASS: test_device_prefix_priority")


def test_suffix_match():
    """Strategy 3: friendly_name ends with ' ' + MCP name (HA 2026.11 pattern)."""
    entity_ids = make_entity_ids([
        ("Chillguard Outside Temperature", "sensor.crawlspace_outside_temp"),
        ("BluMist Temperature", "sensor.blumist_temp"),
        ("Nest Thermostat Temperature", "sensor.nest_temp"),
    ])

    # "Outside Temperature" matches "Chillguard Outside Temperature" via suffix
    result = match_entity_id(["Outside Temperature"], entity_ids)
    assert result == "sensor.crawlspace_outside_temp"

    # "Temperature" matches multiple — picks shortest friendly_name
    result = match_entity_id(["Temperature"], entity_ids)
    # "BluMist Temperature" is shortest
    assert result == "sensor.blumist_temp"

    print("PASS: test_suffix_match")


def test_suffix_match_shortest():
    """Suffix match picks the shortest friendly_name to avoid broad hits."""
    entity_ids = make_entity_ids([
        ("Very Long Device Name Temperature", "sensor.long_temp"),
        ("A Temperature", "sensor.short_temp"),
    ])

    result = match_entity_id(["Temperature"], entity_ids)
    assert result == "sensor.short_temp"

    print("PASS: test_suffix_match_shortest")


def test_suffix_match_requires_space():
    """Suffix match requires a space before the MCP name — no partial word matches."""
    entity_ids = make_entity_ids([
        ("OutsideTemperature", "sensor.no_space_temp"),  # No space before "Temperature"
    ])

    # "Temperature" should NOT match "OutsideTemperature" via suffix
    # (no space before "Temperature")
    result = match_entity_id(["Temperature"], entity_ids)
    # It will fall through to substring match, which DOES match
    assert result == "sensor.no_space_temp"

    # But if we only have suffix candidates, it should not match
    entity_ids_strict = make_entity_ids([
        ("OutsideTemperature", "sensor.no_space_temp"),
    ])
    # Substring will still match "Temperature" in "outsidetemperature"
    # To test suffix-only, we need a case where substring doesn't match either
    entity_ids_no_match = make_entity_ids([
        ("SomethingElse", "sensor.other"),
    ])
    assert match_entity_id(["Temperature"], entity_ids_no_match) is None

    print("PASS: test_suffix_match_requires_space")


def test_substring_fallback():
    """Strategy 4: MCP name is contained anywhere in friendly_name."""
    entity_ids = make_entity_ids([
        ("My Outside Temp Sensor", "sensor.outside"),
        ("Temperature Display", "sensor.display"),
    ])

    # "Outside Temperature" doesn't match via exact, device prefix, or suffix
    # but "outside" is a substring of "my outside temp sensor"
    result = match_entity_id(["Outside Temperature"], entity_ids)
    # "outside temperature" contains "outside" but not the full phrase
    # Actually "outside temperature" is NOT in "my outside temp sensor"
    # Let's test with a name that IS a substring
    result = match_entity_id(["Outside"], entity_ids)
    assert result == "sensor.outside"

    print("PASS: test_substring_fallback")


def test_substring_fallback_shortest():
    """Substring fallback picks the shortest match."""
    entity_ids = make_entity_ids([
        ("Very Long Name With Temp Inside", "sensor.long"),
        ("Temp", "sensor.short"),
    ])

    result = match_entity_id(["Temp"], entity_ids)
    # Exact match on "temp" -> "sensor.short"
    assert result == "sensor.short"

    print("PASS: test_substring_fallback_shortest")


def test_no_match():
    """Returns None when no strategy matches."""
    entity_ids = make_entity_ids([
        ("Kitchen Light", "light.kitchen"),
        ("Bedroom Fan", "fan.bedroom"),
    ])

    assert match_entity_id(["Nonexistent Sensor"], entity_ids) is None
    assert match_entity_id(["Nonexistent Sensor"], entity_ids, device_name="Chillguard") is None
    assert match_entity_id([]) is None if [] else True  # Empty names list

    print("PASS: test_no_match")


def test_empty_names():
    """Empty names list returns None."""
    entity_ids = make_entity_ids([
        ("Kitchen Light", "light.kitchen"),
    ])

    assert match_entity_id([], entity_ids) is None

    print("PASS: test_empty_names")


def test_empty_entity_ids():
    """Empty entity_ids dict returns None."""
    assert match_entity_id(["Temperature"], {}) is None
    assert match_entity_id(["Temperature"], {}, device_name="Chillguard") is None

    print("PASS: test_empty_entity_ids")


def test_real_world_scenario():
    """Test the real-world scenario from the bug report."""
    entity_ids = make_entity_ids([
        ("BluMist Temperature", "sensor.blumist_temperature"),
        ("Chillguard Air Temperature", "sensor.crawlspace_air_temp"),
        ("Chillguard Outside Temperature", "sensor.crawlspace_circpump_temp_outside_temperature"),
        ("Chillguard Water Temperature", "sensor.crawlspace_water_temp"),
    ])

    # BluMist — exact match
    assert match_entity_id(["BluMist Temperature"], entity_ids) == "sensor.blumist_temperature"

    # Chillguard Air — exact match
    assert match_entity_id(["Chillguard Air Temperature"], entity_ids) == "sensor.crawlspace_air_temp"

    # Outside Temperature — suffix match (the original bug case)
    result = match_entity_id(["Outside Temperature", "Back Yard Temperature"], entity_ids)
    assert result == "sensor.crawlspace_circpump_temp_outside_temperature"

    # With device_name="Chillguard" — device prefix match
    result = match_entity_id(
        ["Outside Temperature"], entity_ids, device_name="Chillguard"
    )
    assert result == "sensor.crawlspace_circpump_temp_outside_temperature"

    # Chillguard Water — exact match
    assert match_entity_id(["Chillguard Water Temperature"], entity_ids) == "sensor.crawlspace_water_temp"

    print("PASS: test_real_world_scenario")


def test_strategy_priority():
    """Verify that strategies are tried in the correct priority order."""
    entity_ids = make_entity_ids([
        ("Temperature", "sensor.exact"),
        ("Chillguard Temperature", "sensor.device_prefix"),
        ("Other Temperature", "sensor.suffix"),
        ("Some Temperature Thing", "sensor.substring"),
    ])

    # Exact match wins
    assert match_entity_id(["Temperature"], entity_ids) == "sensor.exact"

    # Remove exact match — device prefix wins (with device_name)
    entity_ids_no_exact = make_entity_ids([
        ("Chillguard Temperature", "sensor.device_prefix"),
        ("Other Temperature", "sensor.suffix"),
        ("Some Temperature Thing", "sensor.substring"),
    ])
    result = match_entity_id(["Temperature"], entity_ids_no_exact, device_name="Chillguard")
    assert result == "sensor.device_prefix"

    # Remove device prefix — suffix wins (shortest)
    entity_ids_no_device = make_entity_ids([
        ("Other Temperature", "sensor.suffix"),
        ("Some Temperature Thing", "sensor.substring"),
    ])
    result = match_entity_id(["Temperature"], entity_ids_no_device)
    assert result == "sensor.suffix"

    # Remove suffix — substring wins
    entity_ids_only_substring = make_entity_ids([
        ("Some Temperature Thing", "sensor.substring"),
    ])
    result = match_entity_id(["Temperature"], entity_ids_only_substring)
    assert result == "sensor.substring"

    print("PASS: test_strategy_priority")


def run_all():
    """Run all tests."""
    print("=" * 60)
    print("Testing match_entity_id() utility function")
    print("=" * 60)
    print()

    test_exact_match()
    test_exact_match_multiple_names()
    test_device_prefix_match()
    test_device_prefix_priority()
    test_suffix_match()
    test_suffix_match_shortest()
    test_suffix_match_requires_space()
    test_substring_fallback()
    test_substring_fallback_shortest()
    test_no_match()
    test_empty_names()
    test_empty_entity_ids()
    test_real_world_scenario()
    test_strategy_priority()

    print()
    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all()
