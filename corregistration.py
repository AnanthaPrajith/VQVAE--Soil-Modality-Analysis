#!/usr/bin/env python3
# pip install rasterio

import argparse
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

def _parse_resampling(name: str) -> Resampling:
    name = name.lower()
    return {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }.get(name, Resampling.bilinear)

def match_to_reference(
    src_path: str,
    ref_path: str,
    out_path: str,
    resampling: Resampling = Resampling.bilinear,
    src_nodata_override=None,
    dst_nodata=np.nan,
    write_mask=True,
    out_mask_path=None,
    any_band_valid=False,
):
    """
    Reproject+resample SRC so it matches REF exactly (same CRS, transform, height, width).
    No cropping — output covers the full REF extent. Areas outside SRC become dst_nodata.
    Optionally writes a 0/1 mask where output pixels came from valid SRC data.
    """
    # Open reference (defines the grid we want)
    with rasterio.open(ref_path) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        H, W = ref.height, ref.width

    # Open source
    with rasterio.open(src_path) as src:
        src_count = src.count
        src_dtype = np.dtype(src.dtypes[0])
        src_nodata = src.nodata if src.nodata is not None else src_nodata_override
        src_tf, src_crs = src.transform, src.crs

        # Choose output dtype: if interpolating or integer source, use float32
        if resampling != Resampling.nearest or not np.issubdtype(src_dtype, np.floating):
            out_dtype = np.float32
        else:
            out_dtype = src_dtype

        out = np.full((src_count, H, W), dst_nodata, dtype=out_dtype)

        for b in range(1, src_count + 1):
            reproject(
                source=rasterio.band(src, b),
                destination=out[b - 1],
                src_transform=src_tf, src_crs=src_crs,
                dst_transform=ref_transform, dst_crs=ref_crs,
                dst_height=H, dst_width=W,
                resampling=resampling,
                src_nodata=src_nodata, dst_nodata=dst_nodata
            )

    # Write aligned raster
    profile = {
        "driver": "GTiff",
        "height": H, "width": W, "count": out.shape[0],
        "crs": ref_crs, "transform": ref_transform,
        "dtype": out.dtype, "nodata": dst_nodata,
        "compress": "deflate", "predictor": 2
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(out)

    # Optional valid-pixel mask (0/1, where 1 = came from valid SRC data)
    if write_mask:
        if dst_nodata is None or (isinstance(dst_nodata, float) and np.isnan(dst_nodata)):
            band_valid = ~np.isnan(out)
        else:
            band_valid = (out != dst_nodata)

        valid = band_valid.any(axis=0) if any_band_valid else band_valid.all(axis=0)
        mask_profile = profile.copy()
        mask_profile.update({"count": 1, "dtype": np.uint8, "nodata": 0})
        if out_mask_path is None:
            out_mask_path = out_path.replace(".tif", "_validmask.tif")
        with rasterio.open(out_mask_path, "w", **mask_profile) as m:
            m.write(valid.astype(np.uint8), 1)

    print(f"[OK] Wrote aligned raster: {out_path}")
    if write_mask:
        print(f"[OK] Wrote valid mask:   {out_mask_path}")

def main():
    ap = argparse.ArgumentParser(
        description="Resample/reproject SRC to exactly match REF grid (size/CRS/transform)."
    )
    ap.add_argument("--src", required=True, help="Source raster to align (e.g., AGBD).")
    ap.add_argument("--ref", required=True, help="Reference raster (e.g., CTM).")
    ap.add_argument("--out", required=True, help="Output path for aligned source.")
    ap.add_argument("--resampling", default="bilinear",
                    choices=["nearest", "bilinear", "cubic"],
                    help="Use 'nearest' for labels; 'bilinear' for continuous.")
    ap.add_argument("--src-nodata", type=float, default=None,
                    help="Override source nodata if metadata is missing.")
    ap.add_argument("--dst-nodata", type=float, default=np.nan,
                    help="Nodata value to write outside source coverage.")
    ap.add_argument("--no-mask", action="store_true",
                    help="Do not write a valid-pixel mask.")
    ap.add_argument("--any-band-valid", action="store_true",
                    help="Mask pixel valid if ANY band is valid (default = ALL bands).")
    args = ap.parse_args()

    match_to_reference(
        src_path=args.src,
        ref_path=args.ref,
        out_path=args.out,
        resampling=_parse_resampling(args.resampling),
        src_nodata_override=args.src_nodata,
        dst_nodata=args.dst_nodata,
        write_mask=not args.no_mask,
        any_band_valid=args.any_band_valid,
    )

if __name__ == "__main__":
    main()
