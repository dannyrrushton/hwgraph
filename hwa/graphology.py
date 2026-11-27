"""Graphology label definitions and rules (from the HBPA labeling scheme).

Labels have two levels:
  1. 7 graphology feature categories (baseline, top margin, letter size, ...).
  2. 8 personality traits, computed from the categories by fixed rules (below).
"""
FEATURE_CATS = {
    "baseline": {0: "descending", 1: "ascending", 2: "straight"},
    "top_margin": {0: "medium_or_bigger", 1: "narrow"},
    "letter_size": {0: "big", 1: "small", 2: "medium"},
    "line_spacing": {0: "big", 1: "small", 2: "medium"},
    "word_spacing": {0: "big", 1: "small", 2: "medium"},
    "pen_pressure": {0: "heavy", 1: "light", 2: "medium"},
    "slant": {0: "extremely_reclined", 1: "a_little_or_moderately_reclined", 2: "a_little_inclined",
              3: "moderately_inclined", 4: "extremely_inclined", 5: "straight", 6: "irregular"},
}

TRAITS = {
    "emotional_stability": ("stable", "not_stable"),
    "mental_energy": ("high_or_average", "low"),
    "modesty": ("observed", "not_observed"),
    "personal_harmony": ("harmonious", "not_harmonious"),
    "lack_of_discipline": ("observed", "not_observed"),
    "poor_concentration": ("observed", "not_observed"),
    "non_communicativeness": ("observed", "not_observed"),
    "social_isolation": ("observed", "not_observed"),
}


def traits_from_categories(c: dict) -> dict:
    """The HBPA rulebook. c = {category_name: integer code}. Returns {trait: 0/1}."""
    b, tm, ls, lsp, ws, pp, sl = (c["baseline"], c["top_margin"], c["letter_size"], c["line_spacing"],
                                   c["word_spacing"], c["pen_pressure"], c["slant"])
    return {
        "emotional_stability": 0 if (sl in (0, 4, 6) or b == 0) else 1,
        "mental_energy": 1 if (pp in (0, 2) or ls in (1, 2)) else 0,
        "modesty": 1 if (tm == 0 or ls == 1) else 0,
        "personal_harmony": 1 if (lsp == 2 and ws == 2) else 0,
        "lack_of_discipline": 1 if (tm == 1 and sl == 6) else 0,
        "poor_concentration": 1 if (ls == 0 and lsp == 1) else 0,
        "non_communicativeness": 1 if (ls == 1 and ws == 0) else 0,
        "social_isolation": 1 if (ws == 0 or lsp == 0) else 0,
    }


def trait_text(trait: str, value: int) -> str:
    pos, neg = TRAITS[trait]
    return pos if value == 1 else neg
