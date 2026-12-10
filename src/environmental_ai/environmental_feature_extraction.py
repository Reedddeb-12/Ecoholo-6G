"""Thin wrapper: the Week 3 deliverables name
``environmental_feature_extraction.py``; the implementation lives in
``src/environmental_ai/feature_extraction.py``. This module re-exports
it so both import paths work.
"""

from src.environmental_ai.feature_extraction import cell_features, tile_summary

__all__ = ["cell_features", "tile_summary"]
