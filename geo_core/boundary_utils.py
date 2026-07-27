"""Rasterize a GeoJSON area-of-interest boundary polygon onto a tile's pixel grid."""
import geopandas as gpd
from rasterio.features import rasterize


def rasterize_boundary_mask(geojson_path, feature_id, transform, out_shape, dst_crs=None):
    """
    Rasterize the polygon whose "id" property matches feature_id from a
    GeoJSON FeatureCollection onto a raster grid.

    Args:
        geojson_path: path to a GeoJSON file with a Polygon per feature, each
            carrying an "id" property matching the caller's feature identifier
        feature_id: the "id" value to select
        transform: rasterio Affine transform of the target grid
        out_shape: (height, width) of the target grid
        dst_crs: reproject the polygon to this CRS before rasterizing, if set
            (boundary GeoJSONs are stored in EPSG:4326; tiles are in local UTM)

    Returns:
        2D bool array, True inside the polygon
    """
    gdf = gpd.read_file(geojson_path)
    feature = gdf[gdf["id"] == feature_id]
    if feature.empty:
        raise ValueError(f"No feature with id={feature_id!r} in {geojson_path}")

    if dst_crs is not None and feature.crs != dst_crs:
        feature = feature.to_crs(dst_crs)

    mask = rasterize(
        [(geom, 1) for geom in feature.geometry],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    return mask.astype(bool)
