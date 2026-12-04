"""External extension of the unchanged edge-slide v1 project.

The original v1 tree is located through the EDGE_SLIDE_V1 environment variable
and imported read-only; nothing in this package writes into it.
"""
from edgeslide_ext._v1path import V1_ROOT, ensure_v1_on_path

__all__ = ["V1_ROOT", "ensure_v1_on_path"]
