"""
IBM Carbon Design System theme for the DSI Streamlit dashboard.

Provides color tokens, global CSS injection, a monoline pictogram icon set
(no emoji, per design system rules), and small render helpers (icon_header,
notification, badge, card) used across dsi_demo/app.py and dsi_demo/tabs/*.

Selectors below were captured from the live Streamlit 1.54 DOM (data-testid
attributes), not guessed, so they should stay stable across patch releases.
"""
import streamlit as st

COLORS = {
    "blue_60": "#0F62FE",
    "blue_70": "#0043CE",
    "blue_10": "#EDF5FF",
    "blue_20": "#D0E2FF",
    "blue_40": "#78A9FF",
    "white": "#FFFFFF",
    "gray_10": "#F4F4F4",
    "gray_20": "#E0E0E0",
    "gray_30": "#C6C6C6",
    "gray_70": "#525252",
    "gray_100": "#161616",
    "green": "#24A148",
    "green_tint": "#DEFBE6",
    "red": "#DA1E28",
    "red_tint": "#FFF1F1",
    "yellow": "#F1C21B",
    "yellow_tint": "#FCF4D6",
}

# Monoline pictograms, 24x24 viewBox, single stroke weight — no emoji.
ICONS = {
    "grid": '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/>'
            '<rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>',
    "shield_check": '<path d="M12 2l8 4v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6l8-4z"/>'
                     '<path d="M8.5 12l2.5 2.5 5-5"/>',
    "shield": '<path d="M12 2l8 4v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6l8-4z"/>',
    "leaf": '<path d="M5 21c0-9 6-15 15-15 0 9-6 15-15 15z"/><path d="M5 21c3-3 6-6 9-11"/>',
    "anchor": '<circle cx="12" cy="5" r="2"/><path d="M12 7v13"/>'
              '<path d="M5 12H2a10 10 0 0 0 10 10 10 10 0 0 0 10-10h-3"/><path d="M8 9l4 3 4-3"/>',
    "trending_up": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 8h.01"/><path d="M11 11h1v6h1"/>',
    "alert": '<path d="M12 3l10 18H2z"/><path d="M12 9v5"/><path d="M12 17h.01"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/>',
    "coal": '<path d="M4 19h16"/><path d="M6 19l6-12 6 12z"/>',
    "palm": '<path d="M12 21V9"/><path d="M12 9c-4-1-6-4-6-7 4 0 6 3 6 7z"/>'
            '<path d="M12 9c4-1 6-4 6-7-4 0-6 3-6 7z"/><path d="M12 9c-3 1-5 3-6 6"/>'
            '<path d="M12 9c3 1 5 3 6 6"/>',
}


def _icon_svg(icon_key, size=20, color="currentColor"):
    body = ICONS.get(icon_key, ICONS["info"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        f'{body}</svg>'
    )


def make_favicon():
    """Solid IBM-Blue square favicon — replaces an emoji page_icon."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (64, 64), COLORS["blue_60"])
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 44, 44], fill=COLORS["white"])
    return img


def inject_theme():
    """Inject global IBM Carbon-style CSS. Call once, right after set_page_config."""
    c = COLORS
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600'
                    '&family=IBM+Plex+Mono:wght@400;500&display=swap');

        html, body, [class^="st-emotion"], .stApp,
        p, span, div, label, button, h1, h2, h3, h4, h5, h6 {{
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}

        /* Streamlit's icon-ligature elements (sidebar collapse arrow, st.status's
           spinner/check/error icon, etc.) rely on the Material Symbols font to turn
           text like "keyboard_double_arrow_right" or "check" into a glyph — matched
           by testid *containing* "Icon" since Streamlit uses several distinct testids
           (stIconMaterial, stExpanderIconCheck, stExpanderIconSpinner, ...) for what
           is otherwise the same icon-font component; excluded from the font override
           above or the ligature renders as literal text. */
        [data-testid*="Icon"] {{
            font-family: 'Material Symbols Rounded' !important;
        }}

        .stApp {{
            background: linear-gradient(135deg, {c['white']} 0%, {c['blue_10']} 55%, {c['blue_20']} 100%);
        }}

        h1, h2, h3, h4, h5, h6,
        [data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {{
            font-weight: 300 !important;
            letter-spacing: -0.01em;
            color: {c['gray_100']} !important;
        }}

        [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] p {{
            color: {c['gray_70']};
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background: {c['white']};
            border-right: 1px solid {c['gray_20']};
        }}

        /* Buttons — Carbon rectangular, square corners, dark-to-blue hierarchy */
        [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"] {{
            border-radius: 0 !important;
            font-weight: 400 !important;
            box-shadow: none !important;
            transition: background-color 120ms ease, border-color 120ms ease;
        }}
        [data-testid="stBaseButton-primary"] {{
            background-color: {c['blue_60']} !important;
            border: 1px solid {c['blue_60']} !important;
            color: {c['white']} !important;
        }}
        [data-testid="stBaseButton-primary"]:hover {{
            background-color: {c['blue_70']} !important;
            border-color: {c['blue_70']} !important;
        }}
        [data-testid="stBaseButton-secondary"] {{
            background-color: {c['white']} !important;
            border: 1px solid {c['gray_100']} !important;
            color: {c['gray_100']} !important;
        }}
        [data-testid="stBaseButton-secondary"]:hover {{
            background-color: {c['gray_10']} !important;
        }}
        /* Button labels render as <p> inside stMarkdownContainer, which the
           global paragraph-color rule further down would otherwise gray out. */
        [data-testid="stBaseButton-primary"] p {{
            color: {c['white']} !important;
        }}
        [data-testid="stBaseButton-secondary"] p {{
            color: {c['gray_100']} !important;
        }}

        /* Inputs — square corners, Carbon gray-10 fill.
           BaseWeb nests an inner nameless div directly around the <input>
           that carries its own dark-theme background/text color, which the
           outer-container rule above doesn't reach — cleared explicitly here. */
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stNumberInputContainer"],
        [data-baseweb="input"] {{
            border-radius: 0 !important;
            border-color: {c['gray_30']} !important;
            background-color: {c['gray_10']} !important;
        }}
        [data-testid="stSelectbox"] div[data-baseweb="select"] *,
        [data-testid="stNumberInputContainer"] * {{
            background-color: transparent !important;
            color: {c['gray_100']} !important;
        }}
        [data-testid="stNumberInputField"] {{
            color: {c['gray_100']} !important;
        }}

        /* Metrics — tabular numerals in Plex Mono. Sized down from Streamlit's
           default (tuned for the wider proportional font) and allowed to wrap
           instead of truncating, since Plex Mono runs wider per character and
           these values sit in narrow 3-up columns. */
        [data-testid="stMetricValue"] {{
            font-family: 'IBM Plex Mono', monospace !important;
            font-weight: 500 !important;
            color: {c['gray_100']} !important;
            font-size: 1.5rem !important;
            white-space: normal !important;
            overflow-wrap: break-word !important;
        }}
        [data-testid="stMetricLabel"] p {{
            color: {c['gray_70']} !important;
            font-size: 0.78rem !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}

        /* Tabs */
        [data-testid="stTabs"] [data-baseweb="tab-list"] {{
            border-bottom: 1px solid {c['gray_20']};
            gap: 8px;
        }}
        [data-testid="stTabs"] button[data-baseweb="tab"] {{
            font-family: 'IBM Plex Sans', sans-serif !important;
            color: {c['gray_70']} !important;
            padding: 8px 16px !important;
        }}
        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: {c['blue_60']} !important;
            font-weight: 500 !important;
        }}
        [data-baseweb="tab-highlight"] {{
            background-color: {c['blue_60']} !important;
            height: 2px !important;
        }}

        /* Alerts — Carbon notification: square corners, colored left border */
        [data-testid="stAlertContainer"] {{
            border-radius: 0 !important;
            border-left-width: 4px !important;
            border-left-style: solid !important;
            box-shadow: none !important;
        }}
        div:has(> [data-testid="stAlertContentError"]) {{
            border-left-color: {c['red']} !important;
            background-color: {c['red_tint']} !important;
        }}
        div:has(> [data-testid="stAlertContentSuccess"]) {{
            border-left-color: {c['green']} !important;
            background-color: {c['green_tint']} !important;
        }}
        div:has(> [data-testid="stAlertContentWarning"]) {{
            border-left-color: {c['yellow']} !important;
            background-color: {c['yellow_tint']} !important;
        }}
        div:has(> [data-testid="stAlertContentInfo"]) {{
            border-left-color: {c['blue_60']} !important;
            background-color: {c['blue_10']} !important;
        }}

        /* Images — square corners, thin border */
        [data-testid="stImage"] img {{
            border: 1px solid {c['gray_20']};
            border-radius: 0;
        }}

        /* Tables */
        [data-testid="stTable"] table {{
            border-radius: 0 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def icon_header(icon_key, title, subtitle=None):
    """Render a Carbon-style section header: square icon tile + Plex-Sans-Light title."""
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:2px;">
            <div style="flex-shrink:0; width:40px; height:40px; display:flex; align-items:center;
                        justify-content:center; background:{COLORS['blue_10']};
                        border:1px solid {COLORS['blue_20']}; color:{COLORS['blue_60']};">
                {_icon_svg(icon_key, size=22)}
            </div>
            <h2 style="margin:0; font-weight:300;">{title}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if subtitle:
        st.caption(subtitle)


def notification(kind, message):
    """Render a Carbon-style inline notification (error/success/warning/info) with an icon."""
    palette = {
        "error": (COLORS["red"], COLORS["red_tint"], "alert"),
        "success": (COLORS["green"], COLORS["green_tint"], "check"),
        "warning": (COLORS["yellow"], COLORS["yellow_tint"], "alert"),
        "info": (COLORS["blue_60"], COLORS["blue_10"], "info"),
    }
    color, tint, icon_key = palette[kind]
    st.markdown(
        f"""
        <div style="display:flex; gap:10px; align-items:flex-start; padding:12px 16px;
                    background:{tint}; border-left:4px solid {color}; margin:8px 0 16px 0;">
            <div style="flex-shrink:0; color:{color}; margin-top:1px;">{_icon_svg(icon_key, size=18)}</div>
            <div style="color:{COLORS['gray_100']}; font-size:0.925rem; line-height:1.45;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge(text, color=None, tint=None):
    """Small square Carbon-style tag."""
    color = color or COLORS["blue_60"]
    tint = tint or COLORS["blue_10"]
    return (
        f'<span style="display:inline-block; padding:2px 8px; background:{tint}; '
        f'color:{color}; font-size:0.75rem; font-weight:500; letter-spacing:0.02em;">{text}</span>'
    )


def site_card(name, type_label, region, commodity):
    icon_key = "coal" if commodity == "coal" else "palm"
    tag_color = COLORS["gray_100"] if commodity == "coal" else COLORS["green"]
    tag_tint = COLORS["gray_10"] if commodity == "coal" else COLORS["green_tint"]
    st.markdown(
        f"""
        <div style="border:1px solid {COLORS['gray_20']}; background:{COLORS['white']};
                    padding:16px; height:100%;">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:10px;">
                <div style="flex-shrink:0; width:32px; height:32px; display:flex; align-items:center;
                            justify-content:center; background:{COLORS['blue_10']}; color:{COLORS['blue_60']};">
                    {_icon_svg(icon_key, size=18)}
                </div>
                <div style="font-weight:500; color:{COLORS['gray_100']};">{name}</div>
            </div>
            <div style="color:{COLORS['gray_70']}; font-size:0.85rem; margin-bottom:10px;">
                {type_label} &middot; {region}
            </div>
            {badge(commodity.upper(), tag_color, tag_tint)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def use_case_card(icon_key, name, priority, description):
    # Deliberately not red/yellow/green here — those are reserved for semantic
    # error/warning/success notifications elsewhere in the UI. Priority uses a
    # separate neutral-to-blue emphasis scale instead.
    priority_colors = {
        "HIGH": (COLORS["white"], COLORS["gray_100"]),
        "MEDIUM": (COLORS["blue_60"], COLORS["blue_10"]),
        "LOW": (COLORS["gray_70"], COLORS["gray_10"]),
    }
    p_color, p_tint = priority_colors.get(priority, (COLORS["gray_70"], COLORS["gray_10"]))
    st.markdown(
        f"""
        <div style="border:1px solid {COLORS['gray_20']}; background:{COLORS['white']};
                    padding:20px; height:100%;">
            <div style="display:flex; align-items:flex-start; justify-content:space-between; gap:12px;">
                <div style="display:flex; align-items:center; gap:10px;">
                    <div style="flex-shrink:0; width:32px; height:32px; display:flex; align-items:center;
                                justify-content:center; background:{COLORS['blue_10']}; color:{COLORS['blue_60']};">
                        {_icon_svg(icon_key, size=18)}
                    </div>
                    <div style="font-weight:500; color:{COLORS['gray_100']};">{name}</div>
                </div>
                {badge(priority, p_color, p_tint)}
            </div>
            <div style="color:{COLORS['gray_70']}; font-size:0.875rem; line-height:1.5; margin-top:12px;">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Facility type -> (folium marker color, Font Awesome 4 icon name). Colors
# echo the same coal=dark/CPO=green split used by site_card's commodity
# badge; ports get blue (the Carbon accent) as a distinct third category.
SITE_MARKER_STYLE = {
    "Coal Mining Concession": ("black", "industry"),
    "Oil Palm Estate": ("green", "leaf"),
    "Coal Export Port": ("blue", "anchor"),
}


def sites_map(sites, height=460):
    """
    Render a folium map of DSI_SITES-shaped site dicts (each needs lat, lon,
    type, region, commodity), color/icon-coded by facility type, centered on
    Indonesia. Imports folium/streamlit-folium lazily since they're a
    heavier optional dependency only this map needs.
    """
    import folium
    from streamlit_folium import st_folium

    m = folium.Map(location=[-2.5, 118.0], zoom_start=5, tiles="CartoDB positron")
    for name, info in sites.items():
        color, icon = SITE_MARKER_STYLE.get(info["type"], ("gray", "map-marker"))
        popup_html = (
            f"<b>{name}</b><br>{info['type']}<br>{info['region']}"
            f"<br>Commodity: {info['commodity'].upper()}"
        )
        folium.Marker(
            location=[info["lat"], info["lon"]],
            tooltip=name,
            popup=folium.Popup(popup_html, max_width=260),
            icon=folium.Icon(color=color, icon=icon, prefix="fa"),
        ).add_to(m)

    # Fit to every site instead of a fixed zoom, so all of them are visible
    # without the user having to pan (Indonesia spans ~35 degrees of longitude).
    lats = [info["lat"] for info in sites.values()]
    lons = [info["lon"] for info in sites.values()]
    m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(40, 40))

    st_folium(m, width=None, height=height, use_container_width=True)


def imagery_panel(pairs):
    """
    Render the real Sentinel-2 photo next to TerraMind's generated land-cover
    classification for each date, clearly labeled as two different things.

    The classification is a flat-colored map of 10 land-cover classes (Trees,
    Water, Bare Ground, ...) — visually abstract, easy to mistake for a fake
    or placeholder image if shown alone. Showing the real photo alongside it
    lets you sanity-check the AI output against what's actually on the
    ground, and confirms the analysis ran on genuine downloaded imagery
    rather than canned output.

    Args:
        pairs: list of (label, s2_tensor, lulc_tensor) tuples
    """
    from dsi_demo.dsi_analysis import lulc_to_rgb, s2_to_rgb

    st.caption(
        "Left: the real downloaded Sentinel-2 satellite photo TerraMind was given as input. "
        "Right: TerraMind's generated land-cover classification — a flat-colored map of 10 "
        "classes (not a photo). Compare them to sanity-check the AI's output yourself."
    )
    for label, s2_tensor, lulc_tensor in pairs:
        col_a, col_b = st.columns(2)
        col_a.image(s2_to_rgb(s2_tensor), caption=f"Sentinel-2 satellite photo — {label}", use_container_width=True)
        col_b.image(lulc_to_rgb(lulc_tensor), caption=f"AI land-cover classification — {label}", use_container_width=True)
