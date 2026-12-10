"""EcoHolo-6G Phase 1, Weeks 3-4 — environmental importance map.

Three priority levels (high / medium / low) per 10 m grid cell, from:
change magnitude (|Δ vegetation fraction|), spatial extent (fraction
of neighbouring cells flagged as changed), detector confidence
(ChangeScore, capped and normalised), classification (mean predicted
vegetation probability in the cell — a changed cell only matters if
it held vegetation), and persistence (fraction of observations in
which the change is present; with a single synthetic pair this is 1
for flagged cells and 0 otherwise — recorded honestly, not inflated).

    score = 0.4 * |Δveg|_norm + 0.3 * ChangeScore_norm
          + 0.2 * veg_probability + 0.1 * spatial_extent

Thresholds from ``configs/preprocessing_config.yaml``:
score >= 0.7 -> high; >= 0.4 -> medium; else low.
The CSV is the format the later semantic encoder consumes: one row
per cell with coordinates, score, level and the components.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_importance_map(change_table: pd.DataFrame,
                         veg_probability: pd.Series | None = None,
                         high_threshold: float = 0.7,
                         medium_threshold: float = 0.4) -> pd.DataFrame:
    """Build the importance map from a change-detection cell table."""
    df = change_table.copy()
    d_veg = np.abs(df["delta_veg_fraction"].to_numpy())
    df["change_magnitude_norm"] = np.clip(d_veg / 0.6, 0.0, 1.0)
    df["change_score_norm"] = np.clip(df["change_score"].to_numpy() / 10.0, 0.0, 1.0)
    if veg_probability is not None:
        df["veg_probability"] = veg_probability.to_numpy()
    else:
        df["veg_probability"] = df["veg_fraction_before"].to_numpy()
    df["veg_probability"] = np.clip(df["veg_probability"].fillna(0.0), 0.0, 1.0)
    # Spatial extent: fraction of the 8 neighbouring cells flagged changed.
    flagged = {}
    for _, r in df.iterrows():
        flagged[(int(r["cell_x"]), int(r["cell_y"]))] = bool(r["flagged_change"])
    extent = []
    for _, r in df.iterrows():
        cx, cy = int(r["cell_x"]), int(r["cell_y"])
        nbs = [flagged.get((cx + dx, cy + dy), False)
               for dx in (-1, 0, 1) for dy in (-1, 0, 1)
               if not (dx == 0 and dy == 0)]
        extent.append(float(np.mean(nbs)) if nbs else 0.0)
    df["spatial_extent"] = extent
    # Persistence: single synthetic pair -> 1 if flagged, else 0.
    df["persistence"] = df["flagged_change"].astype(float)
    df["importance_score"] = (
        0.4 * df["change_magnitude_norm"]
        + 0.3 * df["change_score_norm"]
        + 0.2 * df["veg_probability"]
        + 0.1 * df["spatial_extent"]
    )
    # Excluded cells (too few points / alignment error) get no priority:
    # they are low and marked, never flagged as important.
    df.loc[df["excluded"], "importance_score"] = 0.0
    level = np.where(df["importance_score"] >= high_threshold, "high",
                     np.where(df["importance_score"] >= medium_threshold,
                              "medium", "low"))
    df["priority"] = level
    df["is_synthetic"] = True
    return df


def importance_counts(importance_map: pd.DataFrame) -> dict[str, int]:
    """Cell counts per priority level."""
    return {lvl: int((importance_map["priority"] == lvl).sum())
            for lvl in ("high", "medium", "low")}
