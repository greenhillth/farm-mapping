import os
import folium
from folium.features import GeoJson, GeoJsonTooltip
from branca.element import Element
from branca.colormap import LinearColormap
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import html

# ----------------------------
# CONFIG
# ----------------------------
SHP_PATH = "geodata/farm.shp"
CSV_PATH = "datasets/soil-tests.csv"   # <-- your CSV
METRIC_COLS = ["OM", "P1", "K", "MG", "CA", "PH"]
LEGENDS = {
    "OM": "Soil Organic Matter (%)",
    "P1": "Phosphorus P1 (mg/kg)",
    "K": "Potassium (mg/kg)",
    "MG": "Magnesium (mg/kg)",
    "CA": "Calcium (mg/kg)",
    "PH": "Soil pH"
}

OPTIMAL = {
    "OM": (3.25, 5.2),
    "P1": (40.0, 90.0),
    "K": (245.0, 400.0),
    "MG": (220.0, 440.0),
    "CA": (1950.0, 3450.0),
    "PH": (6.0, 7.0)
}

# ----------------------------
# helpers
# ----------------------------


def ci_get(df, col):
    for c in df.columns:
        if str(c).strip().lower() == str(col).strip().lower():
            return c
    return None


def to_intlike_str(series):
    """Convert numeric/string series to clean int-like strings: 2798980.0 -> '2798980'."""
    s = pd.Series(series)
    # Try numeric first
    as_num = pd.to_numeric(s, errors="coerce")
    mask_num = as_num.notna()
    out = s.astype(str)
    out[mask_num] = as_num[mask_num].astype(np.int64).astype(str)
    # For remaining strings, strip spaces and trailing '.0'
    out = out.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    # Empty/NaN -> np.nan
    out = out.replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return out


def make_numeric(series):
    """Coerce '3,042.8' etc. to floats."""
    return pd.to_numeric(pd.Series(series).astype(str).str.replace(",", "", regex=False), errors="coerce")


# ----------------------------
# shapefile
# ----------------------------
gdf = gpd.read_file(SHP_PATH)
if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(epsg=4326)

# detect ID/name columns in the shapefile
shp_id_col = None
for cand in ["ADSFLDID", "adsfldid", "fieldID", "FIELDID", "ID"]:
    cg = ci_get(gdf, cand)
    if cg:
        shp_id_col = cg
        break

shp_name_col = None
for cand in ["FIELDNAME", "FieldName", "fieldName", "PADDOCK", "Paddock", "NAME", "Name", "LABEL"]:
    cg = ci_get(gdf, cand)
    if cg:
        shp_name_col = cg
        break

if not shp_id_col and not shp_name_col:
    raise ValueError(
        "Shapefile needs an ID (ADSFLDID) or a name column to join on.")

if shp_id_col:
    gdf["fieldID"] = to_intlike_str(gdf[shp_id_col])
if shp_name_col:
    gdf["fieldName"] = gdf[shp_name_col].astype(str).str.strip()

# ----------------------------
# CSV (soil tests)
# ----------------------------
df = pd.read_csv(CSV_PATH)

# normalise keys
excel_id_col = ci_get(df, "ADSFLDID")
excel_name_col = ci_get(df, "FIELDNAME")
date_col = ci_get(df, "Sample Date")

if excel_id_col:
    df["fieldID"] = to_intlike_str(df[excel_id_col])
if excel_name_col:
    df["fieldName"] = df[excel_name_col].astype(str).str.strip()

# parse dates (your CSV is day/month/year)
if date_col:
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")

# fix numeric columns (CA has thousands separators)
for m in METRIC_COLS:
    if ci_get(df, m):
        df[m] = make_numeric(df[m])

# keep the latest sample per field (prefer ID; fallback to name)
if "fieldID" in df.columns and "fieldID" in gdf.columns:
    key = "fieldID"
    df_keyed = df.dropna(subset=[key]).sort_values(date_col or df.columns[0])
    latest = df_keyed.groupby(key, as_index=False).tail(1)
elif "fieldName" in df.columns and "fieldName" in gdf.columns:
    key = "fieldName"
    df_keyed = df.dropna(subset=[key]).sort_values(date_col or df.columns[0])
    latest = df_keyed.groupby(key, as_index=False).tail(1)
else:
    raise ValueError(
        "No common join key between CSV and shapefile (checked fieldID, fieldName).")

# ----------------------------
# merge attributes → polygons
# ----------------------------
merged = gdf.merge(latest, on=key, how="left")

# build a robust property key used by Folium
merged["__key__"] = merged[key].astype(str).str.strip()

# ----------------------------
# map
# ----------------------------

minx, miny, maxx, maxy = merged.total_bounds
center = [(miny + maxy) / 2, (minx + maxx) / 2]
m = folium.Map(location=center, zoom_start=14, tiles="cartodbpositron")

geojson = merged.to_json(default=str)

# ----- Continuous, midpoint-centred layers; show all legends at once -----

key = "__key__"  # already built above

# Palette: red → amber → green → amber → red
PALETTE = ["#f7d200", "#b3e472", "#16a34a", "#89e472", "#b91c1c"]

# How far beyond the optimal band the scale continues before saturating red
MAX_DEV_FACTOR = 1.5


def build_metric_layer(metric, low, high, show=False):
    s = pd.to_numeric(merged[metric], errors="coerce")
    if s.dropna().empty:
        return None, None

    mid = (low + high) / 2.0
    half = (high - low) / 2.0
    base_half = max(half, 1e-9) * MAX_DEV_FACTOR

    obs_min, obs_max = float(s.min()), float(s.max())
    half_extent = max(base_half, abs(obs_min - mid), abs(obs_max - mid))
    vmin, vmax = mid - half_extent, mid + half_extent

    # Diverging colormap centred at mid (vmin, low, mid, high, vmax)
    cmap = LinearColormap(colors=PALETTE, index=[
                          vmin, low, mid, high, vmax], vmin=vmin, vmax=vmax)

    def style_fn(feature):
        val = feature["properties"].get(metric, None)
        try:
            fv = float(val)
        except Exception:
            return {"fillColor": "#e5e7eb", "fillOpacity": 0.4, "color": "#333", "weight": 0.5}
        return {
            "fillColor": cmap(fv),
            "fillOpacity": 0.85,
            "color": "#333333",
            "weight": 0.5,
        }

    layer_name = LEGENDS.get(metric, metric)
    gj = GeoJson(
        data=geojson,
        name=layer_name,
        style_function=style_fn,
        highlight_function=lambda f: {"weight": 1.2, "color": "#000000"},
        tooltip=GeoJsonTooltip(fields=[key, metric], aliases=[
                               "Field", metric], localize=True, sticky=False),
        show=show,
        smooth_factor=0.2,
    )

    # Legend entry (raw-unit ticks: vmin | low | mid | high | vmax)
    def pct(x): return 100 * (x - vmin) / (vmax - vmin)
    grad_css = (
        f"linear-gradient(to right, "
        f"{PALETTE[0]} 0%, "
        f"{PALETTE[1]} {pct(low):.4f}%, "
        f"{PALETTE[2]} {pct(mid):.4f}%, "
        f"{PALETTE[3]} {pct(high):.4f}%, "
        f"{PALETTE[4]} 100%)"
    )
    legend_entry = {
        "title": LEGENDS.get(metric, metric),
        "vmin": vmin, "low": low, "mid": mid, "high": high, "vmax": vmax,
        "grad": grad_css,
    }
    return gj, legend_entry


# Build layers + collect legend entries
legend_entries = []
first_shown = False
for metric in METRIC_COLS:
    if metric not in merged.columns or metric not in OPTIMAL:
        continue
    lo, hi = OPTIMAL[metric]
    layer, entry = build_metric_layer(metric, lo, hi, show=(not first_shown))
    if layer is None:
        continue
    layer.add_to(m)
    legend_entries.append(entry)
    first_shown = True  # only the very first one is shown by default

# Single panel containing ALL legends
if legend_entries:
    blocks = []
    for e in legend_entries:
        blocks.append(f"""
      <div style="margin:8px 0 12px 0;">
        <div style="font-weight:600;margin-bottom:6px;">{html.escape(e['title'])}</div>
        <div style="height:12px; background: {e['grad']}; border:1px solid #999;"></div>
        <div style="display:flex; justify-content:space-between; margin-top:4px;">
          <span>{e['vmin']:.0f}</span><span>{e['low']:.0f}</span>
          <span>{e['mid']:.0f}</span><span>{e['high']:.0f}</span><span>{e['vmax']:.0f}</span>
        </div>
      </div>
        """)
    legend_panel = f"""
    <div id="all-metric-legends" style="
      position: fixed; bottom: 18px; left: 18px; z-index: 9999;
      max-height: 46vh; overflow: auto;
      background: white; padding: 10px 12px; border: 1px solid #ccc; border-radius: 6px;
      font-size: 12px; box-shadow: 0 1px 4px rgba(0,0,0,0.2);">
      <div style="font-weight:700; margin-bottom:6px;">Legends</div>
      {''.join(blocks)}
    </div>
    """
    m.get_root().html.add_child(Element(legend_panel))

folium.LayerControl(collapsed=False).add_to(m)

os.makedirs("export", exist_ok=True)
m.save("export/soil_tests_map.html")
print("Map written to export/soil_tests_map.html")
