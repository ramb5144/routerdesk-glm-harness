"""Small, explicit prompt profiles; upstream archives are never executed or loaded."""

import copy
import json
from pathlib import Path


PROMPT_ROOT = Path(__file__).resolve().parent / "prompts"
PROFILES = ("astra-local", "minimal")
DEFAULT_PROFILE = "astra-local"


def adapt_profile(name, fallback_prompt, definitions, tools_enabled=True):
    """Keep executable schemas intact; adapt only behavior and tool descriptions."""
    if name not in PROFILES:
        raise ValueError("Unknown prompt profile: " + name)
    definitions = copy.deepcopy(definitions)
    if name == "minimal":
        return fallback_prompt, definitions
    folder = PROMPT_ROOT / "astra-local"
    behavior = (folder / "system.md").read_text(encoding="utf-8").strip()
    descriptions = json.loads((folder / "tools.json").read_text(encoding="utf-8"))
    known = {tool["function"]["name"] for tool in definitions}
    if set(descriptions) != known or any(not isinstance(value, str) for value in descriptions.values()):
        raise ValueError("Prompt descriptions must match the implemented local tools exactly.")
    if tools_enabled:
        for definition in definitions:
            function = definition["function"]
            function["description"] = descriptions[function["name"]]
        behavior += "\n\n" + fallback_prompt
    else:
        behavior += "\n\nTools are disabled in this chat. Do not claim to inspect files or execute commands."
    return behavior, definitions
