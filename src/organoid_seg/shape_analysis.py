"""Compatibility re-export. The code now lives in:

- stats_funcs   : label_statistics (moments, overlaps, touches_border), package_stats
- mesh_funcs    : label_mesh, label_meshes, mesh_stats, save_meshes_npz, export_mesh_scene*
- nematic_funcs : extract_nematics_3d, symmetrize_matrix, matrix_rsqrt, congruence_transform
- label_funcs   : fill_holes_labels, shrink_labels*, get_connected_labels

Originally copied from camilla/shapes/shape_analysis.py on 2026-11-27.
label_statistics no longer builds meshes (add_meshes / orient_meshes are gone):
call mesh_funcs.label_meshes separately.
"""

from .label_funcs import get_connected_labels  # noqa: F401
from .mesh_funcs import label_mesh, label_meshes, mesh_padding  # noqa: F401
from .nematic_funcs import extract_nematics_3d  # noqa: F401
from .stats_funcs import label_statistics  # noqa: F401
