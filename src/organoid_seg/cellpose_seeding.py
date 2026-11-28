"""Nucleus-seeded cell instance segmentation from Cellpose flows.

Moved from scripts/cellpose_run.py / notebooks/04_cellpose_tds.ipynb
(both held identical copies).
"""

import numpy as np
import torch
from cellpose import dynamics
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree


def nucleus_seeded_cellpose(dP,cellprob,nuclei,cellprob_threshold=0.0,niter=200,spacing=None,max_seed_distance=None,device=None,):
    ndim = nuclei.ndim

    if spacing is None:
        spacing = np.ones(ndim)

    spacing = np.asarray(spacing, dtype=float)

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    # ---------------------------------------------------------
    # Get nucleus centers
    # ---------------------------------------------------------

    nucleus_ids = []
    nucleus_centers = []

    for nucleus_id, slices in enumerate(find_objects(nuclei), start=1):

        if slices is None:
            continue

        local = nuclei[slices] == nucleus_id
        coords = np.nonzero(local)

        if len(coords[0]) == 0:
            continue

        center = np.array([
            coord.mean() + sl.start
            for coord, sl in zip(coords, slices)
        ])

        nucleus_ids.append(nucleus_id)
        nucleus_centers.append(center)

    nucleus_ids = np.asarray(nucleus_ids)
    nucleus_centers = np.asarray(nucleus_centers)

    if len(nucleus_ids) == 0:
        return np.zeros_like(nuclei)

    # Physical coordinates
    tree = cKDTree(nucleus_centers * spacing)

    # ---------------------------------------------------------
    # Cellpose dynamics
    # ---------------------------------------------------------

    iscell = cellprob > cellprob_threshold
    inds = np.nonzero(iscell)

    if len(inds[0]) == 0:
        return np.zeros_like(nuclei)

    # This mirrors Cellpose's own dynamics
    p_final = dynamics.follow_flows(
        dP * iscell / 5.0,
        inds=inds,
        niter=niter,
        device=device,
    )

    if torch.is_tensor(p_final):
        p_final = p_final.detach().cpu().numpy()

    # Final endpoint of every Cellpose-positive voxel
    endpoints = np.rint(p_final.T).astype(np.int32)

    for k in range(ndim):
        endpoints[:, k] = np.clip(
            endpoints[:, k],
            0,
            nuclei.shape[k] - 1,
        )

    # ---------------------------------------------------------
    # Assign each UNIQUE endpoint to its nearest nucleus
    # ---------------------------------------------------------

    unique_endpoints, inverse = np.unique(
        endpoints,
        axis=0,
        return_inverse=True,
    )

    distances, nearest = tree.query(
        unique_endpoints * spacing
    )

    endpoint_labels = nucleus_ids[nearest]

    # Optional: reject flow basins whose attractor is too far
    # from any nucleus
    if max_seed_distance is not None:
        endpoint_labels[distances > max_seed_distance] = 0

    pixel_labels = endpoint_labels[inverse]

    # ---------------------------------------------------------
    # Put labels back onto original voxels
    # ---------------------------------------------------------

    cells = np.zeros_like(nuclei, dtype=np.uint32)
    cells[inds] = pixel_labels

    # Guarantee nucleus belongs to its own cell
    cells[nuclei > 0] = nuclei[nuclei > 0]

    return cells
