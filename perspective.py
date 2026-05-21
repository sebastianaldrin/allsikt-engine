"""Optional perspective comparison.

When a story is covered by several sources, the engine can group those sources
by a "stance" axis and have the LLM compare how each side framed the same event.
This is the engine's most distinctive output — it doesn't just dedupe coverage,
it contrasts it.

Two presets ship:

  commercial  vendor vs. independent   (default — "is this the vendor's spin or
                                         independent coverage? hype or substance?")
  political   left / center / right    (media-bias use case, à la Ground News)

Configure with two env vars:

  PERSPECTIVE_COMPARISON_ENABLED=1
  PERSPECTIVE_AXIS=commercial          # commercial | political

A source's stance comes from Source.stance. If that's unset and the axis is
'commercial', it falls back to Source.is_official (official -> vendor, else
independent), so the feature works out of the box with no extra data.
"""
import os

PRESETS = {
    "commercial": {
        "label": "commercial interest",
        # order matters: it's the order shown in the prompt + output
        "stances": {
            "vendor": "first-party / vendor sources (the company behind the product, its blog or docs)",
            "independent": "independent coverage (third-party press, community, analysts)",
        },
        "default_stance": "independent",
    },
    "political": {
        "label": "political lean",
        "stances": {
            "left": "left-leaning sources",
            "center": "center / centrist sources",
            "right": "right-leaning sources",
        },
        "default_stance": "center",
    },
}

ENABLED = os.getenv("PERSPECTIVE_COMPARISON_ENABLED", "1") == "1"
AXIS = os.getenv("PERSPECTIVE_AXIS", "commercial")


def get_preset():
    return PRESETS.get(AXIS, PRESETS["commercial"])


def resolve_stance(article):
    """Return the stance label for an article's source on the configured axis."""
    preset = get_preset()
    src = getattr(article, "source_obj", None)
    if src is not None:
        explicit = getattr(src, "stance", None)
        if explicit and explicit in preset["stances"]:
            return explicit
        if AXIS == "commercial":
            return "vendor" if getattr(src, "is_official", False) else "independent"
    return preset["default_stance"]


def prompt_section():
    """The ===PERSPECTIVE=== block injected into the summary prompt."""
    preset = get_preset()
    lines = ["===PERSPECTIVE==="]
    for stance, desc in preset["stances"].items():
        lines.append(
            f"{stance.upper()}: [how {desc} framed the story — "
            f"if none are present in the data, write 'No {stance} coverage in this group']"
        )
    return lines
