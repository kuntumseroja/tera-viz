"""Shared lon/lat <-> local UTM projection helper for DSI site tiles.

Ported from pln_demo/download_indonesia_data.py:83-89, generalized into a
shared util since both the downloader and the synthetic-boundary generator
need it.
"""
from pyproj import Transformer


def latlon_to_utm(lat, lon):
    """Return (epsg_code, utm_x, utm_y) for a WGS84 lon/lat point."""
    zone_number = int((lon + 180) / 6) + 1
    epsg = (32600 + zone_number) if lat >= 0 else (32700 + zone_number)
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    utm_x, utm_y = transformer.transform(lon, lat)
    return epsg, utm_x, utm_y
