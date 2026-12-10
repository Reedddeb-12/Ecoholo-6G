"""EcoHolo-6G Phase 1, Week 3 — TreeSatAI Sentinel-2 2D temporal sanity check.

REAL 2D temporal signal only (dataset_selection.md §4, rule 3). This is
NOT validation of the 3D change detector: TreeSatAI has no point
clouds. Method: the TreeSatAI GeoJSON (p.GeoJSON) gives one YEAR per
sample (aerial orthophoto year) plus coordinates; samples whose
coordinates coincide within 10 m but whose YEAR differs are the same
forest location observed in different years. For each such pair the
Sentinel-2 60 m patch is read from s2.zip (12 bands, documented order
B02, B03, B04, B08, B05, B06, B07, B8A, B11, B12, B01, B09 — see the
benchmark documentation PDF) and mean NDVI = (B08 - B04)/(B08 + B04)
is compared across years. A large |ΔNDVI| at a co-located pair is
consistent with real vegetation change; the check only establishes
that the real 2D signal varies over time, it does not calibrate the
3D detector.
"""

from __future__ import annotations

import json
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

# S2 band order (benchmark doc PDF, "sensor sources" page).
BANDS = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A",
         "B11", "B12", "B01", "B09"]
RED = BANDS.index("B04")
NIR = BANDS.index("B08")


def load_geojson_features():
    import io
    z = zipfile.ZipFile(PROJECT_ROOT / "data" / "raw" / "treesatai"
                        / "geojson.zip")
    raw = z.read("geojson/p.GeoJSON")
    return json.loads(raw.decode("utf-8"))["features"]


def find_multiyear_pairs(features, max_pairs=20):
    """Group samples by 10 m coordinate cell; keep groups with >=2 years."""
    groups = defaultdict(list)
    for f in features:
        x, y = f["geometry"]["coordinates"]
        key = (round(x / 10.0), round(y / 10.0))
        groups[key].append(f)
    pairs = []
    for key, fs in groups.items():
        by_year = {}
        for f in fs:
            by_year.setdefault(f["properties"]["YEAR"], f)
        years = sorted(by_year)
        if len(years) >= 2:
            pairs.append((by_year[years[0]], by_year[years[-1]]))
            if len(pairs) >= max_pairs:
                break
    return pairs, len(groups)


def mean_ndvi(tif_path):
    import tifffile
    arr = tifffile.imread(str(tif_path))
    # arr: (h, w, bands) for the 60 m patches (6x6 px at 10 m).
    if arr.ndim == 3 and arr.shape[0] == len(BANDS):
        arr = np.moveaxis(arr, 0, -1)  # (bands, h, w) -> (h, w, bands)
    red = arr[:, :, RED].astype(np.float64)
    nir = arr[:, :, NIR].astype(np.float64)
    denom = nir + red
    ndvi = np.where(denom > 0, (nir - red) / np.maximum(denom, 1e-9), np.nan)
    return float(np.nanmean(ndvi)), arr.shape


def main():
    import tempfile
    t0 = time.time()
    features = load_geojson_features()
    pairs, n_groups = find_multiyear_pairs(features)
    print(f"{len(features)} geojson samples in {n_groups} 10-m cells; "
          f"{len(pairs)} co-located multi-year pairs examined")
    z = zipfile.ZipFile(PROJECT_ROOT / "data" / "raw" / "treesatai" / "s2.zip")
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for f1, f2 in pairs:
            for f in (f1, f2):
                img_id = f["properties"]["IMG_ID"]  # e.g. Fagus_..._BI_NLF
                name = f"s2/60m/{img_id}.tif"
                if name not in z.namelist():
                    print(f"  missing S2 patch: {name}")
                    break
            else:
                p1 = Path(td) / f"{f1['properties']['IMG_ID']}.tif"
                p2 = Path(td) / f"{f2['properties']['IMG_ID']}.tif"
                p1.write_bytes(z.read(f"s2/60m/{f1['properties']['IMG_ID']}.tif"))
                p2.write_bytes(z.read(f"s2/60m/{f2['properties']['IMG_ID']}.tif"))
                ndvi1, shape = mean_ndvi(p1)
                ndvi2, _ = mean_ndvi(p2)
                y1, y2 = f1["properties"]["YEAR"], f2["properties"]["YEAR"]
                rows.append({"img_id_1": f1["properties"]["IMG_ID"],
                             "year_1": y1, "ndvi_1": round(ndvi1, 4),
                             "img_id_2": f2["properties"]["IMG_ID"],
                             "year_2": y2, "ndvi_2": round(ndvi2, 4),
                             "delta_ndvi": round(ndvi2 - ndvi1, 4),
                             "patch_shape": str(shape)})
                print(f"  {y1} -> {y2}: NDVI {ndvi1:.3f} -> {ndvi2:.3f} "
                      f"(Δ {ndvi2 - ndvi1:+.3f})")
    if rows:
        deltas = np.array([r["delta_ndvi"] for r in rows])
        print(f"pairs={len(rows)} mean|ΔNDVI|={np.abs(deltas).mean():.4f} "
              f"max|ΔNDVI|={np.abs(deltas).max():.4f} "
              f"pairs with |ΔNDVI|>0.1: {int((np.abs(deltas) > 0.1).sum())}")
        out = PROJECT_ROOT / "experiments" / "results" / "treesatai_2d_check.csv"
        import pandas as pd
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"saved {out}")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
