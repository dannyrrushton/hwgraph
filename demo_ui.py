"""Look and feel of the web demo: an ethereal theme and the trait heat-map.

The heat-map encodes one magnitude (the chance each trait applies, 0-1) with a single blue hue,
pale to deep. Colors are mixed in OKLab and chosen separately for light and dark mode. Only the
large percentage sits on the colored swatch (it clears 3:1 against every step); small text sits
on the card. Each tile explains its rule on hover or keyboard focus.
"""
import html

import numpy as np

from hwa.graphology import TRAIT_RULES_TEXT, TRAITS

# ------------------------------------------------------------------ color (OKLab mixing, WCAG contrast)
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def _lin(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _hex(lin):
    c = np.clip(lin, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return "#%02x%02x%02x" % tuple(np.round(255 * c).astype(int))


def _mix(a, b, t):
    oa, ob = (_M2 @ np.cbrt(_M1 @ _lin(h)) for h in (a, b))
    return _hex(np.linalg.solve(_M1, np.linalg.solve(_M2, oa * (1 - t) + ob * t) ** 3))


def _contrast(a, b):
    la, lb = sorted(float(np.dot([0.2126, 0.7152, 0.0722], _lin(h))) for h in (a, b))
    return (lb + 0.05) / (la + 0.05)


# one hue, pale -> deep through a vivid mid-blue; dark mode is its own ramp (dim -> luminous), not an inversion
RAMP = {"light": ("#f1f6fd", "#5a9fef", "#0e3d7e"), "dark": ("#13213a", "#3b7dd8", "#cce3fd")}  # low, mid, high
INKS = {"light": ("#0f1f3d", "#ffffff"), "dark": ("#0a1426", "#eef5ff")}


def heat(p, mode):
    """(fill, ink) for probability p: ink is whichever of the mode's two inks contrasts more."""
    lo, mid, hi = RAMP[mode]               # a mid stop keeps the middle blue rather than slate
    p = float(p)
    fill = _mix(lo, mid, p / 0.5) if p <= 0.5 else _mix(mid, hi, (p - 0.5) / 0.5)
    ink = max(INKS[mode], key=lambda i: _contrast(fill, i))
    return fill, ink


def _gradient(mode, n=11):
    return ", ".join(f"{heat(t, mode)[0]} {t * 100:.0f}%" for t in np.linspace(0, 1, n))


# ------------------------------------------------------------------ trait heat-map
BORDERLINE = (0.4, 0.6)


def _pct(p):
    return "<1%" if p < 0.005 else (">99%" if p > 0.995 else f"{p * 100:.0f}%")


def _words(s):
    return s.replace("_", " ")


def _title(t):
    return _words(t).capitalize().replace("Non ", "Non-")


def trait_heatmap(res):
    tiles = []
    for t, d in res["personality_traits"].items():
        p = d["probability_observed"]
        how = "classifier"
        if p is None:
            p, how = d["probability_from_categories"], "rules"
        (fl, il), (fd, idk) = heat(p, "light"), heat(p, "dark")
        borderline = BORDERLINE[0] <= p <= BORDERLINE[1]
        pos = _words(TRAITS[t][0])
        verdict = ""
        if "correct" in d:
            verdict = ('<span class="hm-ok">✓ matches label</span>' if d["correct"]
                       else f'<span class="hm-miss">✗ label: {html.escape(_words(d["actual"]))}</span>')
        method = ("Predicted by a trained trait classifier; the rule is shown for reference."
                  if how == "classifier" else
                  "Worked out from the 7 category readings with this rule; the percentage weighs "
                  "every possible reading by its probability.")
        tiles.append(f"""
<div class="hm-tile{' hm-borderline' if borderline else ''}" tabindex="0"
     aria-label="{html.escape(_words(t))}: {_pct(p)} chance of {html.escape(pos)}; predicted {html.escape(_words(d['predicted']))}">
  <div class="hm-swatch" style="--hl:{fl};--il:{il};--hd:{fd};--id:{idk}">
    <span class="hm-pct">{_pct(p)}</span>{'<span class="hm-flag">borderline</span>' if borderline else ''}
  </div>
  <div class="hm-body">
    <div class="hm-name">{html.escape(_title(t))}</div>
    <div class="hm-sub">chance of “{html.escape(pos)}”</div>
    <div class="hm-pred">{html.escape(_words(d['predicted']))}</div>
    <div class="hm-meta">{how}{' · ' + verdict if verdict else ''}</div>
  </div>
  <div class="hm-tip" role="tooltip"><b>{html.escape(_title(t))}</b><br>
    {html.escape(TRAIT_RULES_TEXT[t])}<br><span>{method}</span></div>
</div>""")
    legend = f"""
<div class="hm-legend" aria-hidden="true">
  <span>unlikely</span>
  <div class="hm-scale" style="--gl:linear-gradient(90deg, {_gradient('light')});--gd:linear-gradient(90deg, {_gradient('dark')})"></div>
  <span>likely</span>
  <span class="hm-legend-note"><i class="hm-dash"></i> borderline (40–60%)</span>
</div>"""
    return f"""<section class="hm" aria-label="Personality trait heat-map">
  <h3 class="hm-title">Personality traits</h3>
  <p class="hm-lede">How likely each trait is, by the graphology rules. Deeper blue means more likely.
  Hover or tab to a tile to see its rule.</p>
  {legend}
  <div class="hm-grid">{''.join(tiles)}</div>
</section>"""


EMPTY_HEATMAP = """<section class="hm hm-empty"><h3 class="hm-title">Personality traits</h3>
<p class="hm-lede">Press <b>Analyze</b> to see the trait heat-map.</p></section>"""


def hero():
    return """<header class="eth-hero">
  <p class="eth-kicker">one page in · one reading out</p>
  <h1>Handwriting Analysis</h1>
  <p class="eth-lede">The sample page below has already been read for you; its results are further down.
  To try your own, drop a photo or scan of a handwritten page onto the image box and press <b>Analyze</b>.</p>
</header>"""


# ------------------------------------------------------------------ theme + css
HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@300;400;500'
        '&family=Nunito+Sans:wght@300;400;600&display=swap" rel="stylesheet">')


MIST_LIGHT = ("radial-gradient(60vw 45vh at 12% 8%, rgba(147, 197, 253, 0.55), transparent 70%), "
              "radial-gradient(55vw 40vh at 92% 12%, rgba(191, 219, 254, 0.55), transparent 70%), "
              "radial-gradient(70vw 50vh at 75% 95%, rgba(165, 243, 252, 0.40), transparent 70%), "
              "radial-gradient(50vw 40vh at 5% 85%, rgba(186, 230, 253, 0.45), transparent 70%), #f5f8fd")
MIST_DARK = ("radial-gradient(60vw 45vh at 12% 8%, rgba(37, 99, 235, 0.32), transparent 70%), "
             "radial-gradient(55vw 40vh at 92% 12%, rgba(56, 189, 248, 0.12), transparent 70%), "
             "radial-gradient(70vw 50vh at 75% 95%, rgba(20, 184, 166, 0.14), transparent 70%), "
             "radial-gradient(50vw 40vh at 5% 85%, rgba(59, 130, 246, 0.20), transparent 70%), #0a1122")


def theme():
    import gradio as gr
    glass = "rgba(255, 255, 255, 0.55)"
    glass_dark = "rgba(18, 30, 56, 0.55)"
    return gr.themes.Soft(
        primary_hue="blue", secondary_hue="sky", neutral_hue="slate",
        font=[gr.themes.GoogleFont("Nunito Sans"), "system-ui", "sans-serif"],
        radius_size="lg",
    ).set(
        body_background_fill=MIST_LIGHT,
        body_background_fill_dark=MIST_DARK,
        body_text_color="#1e2b4a",
        body_text_color_dark="#e4edff",
        body_text_color_subdued="#51607f",
        body_text_color_subdued_dark="#a9bbd8",
        block_background_fill=glass,
        block_background_fill_dark=glass_dark,
        block_border_color="rgba(255, 255, 255, 0.8)",
        block_border_color_dark="rgba(176, 206, 255, 0.14)",
        block_shadow="0 8px 32px rgba(37, 99, 235, 0.10)",
        block_shadow_dark="0 8px 32px rgba(0, 0, 0, 0.35)",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        panel_background_fill="transparent",
        panel_background_fill_dark="transparent",
        button_primary_background_fill="linear-gradient(120deg, #60a5fa, #93c5fd 55%, #a5f3fc)",
        button_primary_background_fill_hover="linear-gradient(120deg, #4f97f5, #7fb8fb 55%, #8eeaf6)",
        button_primary_background_fill_dark="linear-gradient(120deg, #2563eb, #3b82f6 55%, #0ea5e9)",
        button_primary_text_color="#0b1e3f",
        button_primary_text_color_dark="#ffffff",
        button_primary_shadow="0 6px 24px rgba(96, 165, 250, 0.35)",
        input_background_fill="rgba(255, 255, 255, 0.6)",
        input_background_fill_dark="rgba(10, 20, 44, 0.6)",
    )


CSS = """
/* ---------- atmosphere: soft colour fields stay put while the page scrolls ---------- */
body, gradio-app { background-attachment: fixed !important; }
.gradio-container { background: transparent !important; }

.block { backdrop-filter: blur(14px) saturate(1.2); -webkit-backdrop-filter: blur(14px) saturate(1.2); }

/* ---------- type ---------- */
.eth-hero { text-align: center; padding: 28px 16px 8px; }
.eth-hero h1, .hm-title, .eth-section h2, .eth-section h3 {
  font-family: "Cormorant Garamond", Georgia, serif; font-weight: 400; letter-spacing: 0.02em;
}
.eth-hero h1 {
  font-size: clamp(2.4rem, 6vw, 3.6rem); margin: 0; line-height: 1.05;
  background: linear-gradient(100deg, #1d4ed8, #3b82f6 40%, #38bdf8 75%, #60a5fa);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  text-shadow: 0 0 40px rgba(96, 165, 250, 0.25);
}
.dark .eth-hero h1 { background-image: linear-gradient(100deg, #bfdbfe, #e0f2fe 45%, #93c5fd); }
.eth-kicker { text-transform: uppercase; letter-spacing: 0.32em; font-size: 0.72rem; opacity: 0.7; margin: 0 0 6px; }
.eth-lede { max-width: 56ch; margin: 10px auto 0; opacity: 0.85; line-height: 1.55; }
.eth-section h3 { font-size: 1.5rem; margin: 4px 0 8px; }
.eth-section table { font-size: 0.9rem; border-collapse: separate !important; border-spacing: 0;
  border: 1px solid rgba(59, 130, 246, 0.22) !important; border-radius: 14px; overflow: hidden;
  background: rgba(255, 255, 255, 0.35); display: block; max-width: 100%; overflow-x: auto; }
.dark .eth-section table { background: rgba(10, 20, 44, 0.35); border-color: rgba(147, 197, 253, 0.18) !important; }
.eth-section th, .eth-section td { border: none !important; padding: 7px 12px !important;
  border-bottom: 1px solid rgba(59, 130, 246, 0.12) !important; vertical-align: top; }
.eth-section tr:last-child td { border-bottom: none !important; }
.eth-section th { font-weight: 600; background: rgba(59, 130, 246, 0.08); }
.eth-section td:not(:last-child), .eth-section th { white-space: nowrap; }
.eth-note { font-size: 0.85rem; opacity: 0.75; font-style: italic; text-align: center; }

/* ---------- trait heat-map ---------- */
.hm { padding: 4px 2px; }
.hm-title { font-size: 1.6rem; margin: 0 0 2px; }
.hm-lede { margin: 0 0 12px; opacity: 0.8; font-size: 0.92rem; }
.hm-legend { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 0.8rem;
  margin-bottom: 14px; color: var(--body-text-color-subdued); }
.hm-scale { flex: 0 1 220px; height: 10px; border-radius: 999px; background: var(--gl);
  box-shadow: inset 0 0 0 1px rgba(14, 61, 126, 0.12); }
.dark .hm-scale { background: var(--gd); box-shadow: inset 0 0 0 1px rgba(204, 227, 253, 0.15); }
.hm-legend-note { margin-left: auto; display: inline-flex; align-items: center; gap: 6px; }
.hm-dash { display: inline-block; width: 18px; height: 12px; border-radius: 4px;
  border: 1.5px dashed currentColor; }
.hm-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 860px) { .hm-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.hm-tile { position: relative; border-radius: 18px; overflow: visible; outline: none;
  background: rgba(255, 255, 255, 0.5); border: 1px solid rgba(255, 255, 255, 0.85);
  box-shadow: 0 6px 22px rgba(37, 99, 235, 0.08);
  transition: transform 0.35s ease, box-shadow 0.35s ease; }
.dark .hm-tile { background: rgba(18, 30, 56, 0.5); border-color: rgba(176, 206, 255, 0.12);
  box-shadow: 0 6px 22px rgba(0, 0, 0, 0.3); }
.hm-tile:hover, .hm-tile:focus-visible { transform: translateY(-3px);
  box-shadow: 0 12px 34px rgba(59, 130, 246, 0.22); }
.hm-tile:focus-visible { box-shadow: 0 0 0 2px #3b82f6, 0 12px 34px rgba(59, 130, 246, 0.22); }
.hm-swatch { position: relative; height: 76px; border-radius: 17px 17px 6px 6px; margin: 4px 4px 0;
  display: flex; align-items: center; justify-content: center; background: var(--hl); color: var(--il) !important;
  box-shadow: inset 0 0 0 1px rgba(14, 61, 126, 0.10), inset 0 -18px 30px rgba(255, 255, 255, 0.10); }
.dark .hm-swatch { background: var(--hd); color: var(--id) !important;
  box-shadow: inset 0 0 0 1px rgba(204, 227, 253, 0.10); }
.hm-pct, .hm-flag { color: inherit !important; }
.hm-pct { font-family: "Cormorant Garamond", Georgia, serif; font-size: 2.1rem; font-weight: 500;
  font-variant-numeric: lining-nums tabular-nums; letter-spacing: 0.01em; }
.hm-borderline .hm-swatch { outline: 1.5px dashed var(--body-text-color-subdued); outline-offset: 3px; }
.hm-flag { position: absolute; top: 6px; right: 9px; font-size: 0.62rem; letter-spacing: 0.14em;
  text-transform: uppercase; opacity: 0.9; }
.hm-body { padding: 10px 12px 12px; }
.hm-name { font-weight: 600; font-size: 0.95rem; overflow-wrap: anywhere; hyphens: auto; }
.hm-sub { font-size: 0.78rem; color: var(--body-text-color-subdued); }
.hm-pred { display: inline-block; margin-top: 8px; padding: 2px 10px; border-radius: 999px; font-size: 0.82rem;
  background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.28); }
.dark .hm-pred { background: rgba(147, 197, 253, 0.10); border-color: rgba(147, 197, 253, 0.25); }
.hm-meta { margin-top: 8px; font-size: 0.74rem; color: var(--body-text-color-subdued); }
.hm-ok, .hm-miss { white-space: nowrap; }
.hm-tip { position: absolute; z-index: 20; left: 50%; bottom: calc(100% + 10px); width: min(260px, 80vw);
  transform: translate(-50%, 6px); opacity: 0; pointer-events: none; transition: opacity 0.25s, transform 0.25s;
  padding: 10px 12px; border-radius: 12px; font-size: 0.8rem; line-height: 1.45;
  background: rgba(255, 255, 255, 0.98); color: #0f1f3d; border: 1px solid rgba(59, 130, 246, 0.25);
  box-shadow: 0 10px 30px rgba(14, 61, 126, 0.18); backdrop-filter: blur(10px); }
.hm-tip span { display: block; margin-top: 6px; color: #51607f; }
.dark .hm-tip { background: rgba(12, 22, 44, 0.98); color: #e8f0ff; border-color: rgba(147, 197, 253, 0.25); }
.dark .hm-tip span { color: #a9bbd8; }
.hm-tile:hover .hm-tip, .hm-tile:focus-visible .hm-tip { opacity: 1; transform: translate(-50%, 0); }
@media (prefers-reduced-motion: reduce) { .hm-tile, .hm-tip { transition: none; } }
@media (max-width: 480px) { .hm-grid { gap: 8px; }
  .hm-pct { font-size: 1.7rem; } .hm-swatch { height: 64px; } }
"""
