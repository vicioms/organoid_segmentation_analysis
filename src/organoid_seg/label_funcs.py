"""Operations on label images (no statistics, no meshes)."""

import numpy as np
import scipy.ndimage as ndi
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter
from skimage.segmentation import expand_labels


def fill_holes_labels(labels):
    out = labels.copy()
    objects = ndi.find_objects(labels)

    for lab, sl in enumerate(objects, start=1):
        if sl is None:
            continue

        local = labels[sl]
        mask = local == lab
        filled = ndi.binary_fill_holes(mask, structure=ndi.generate_binary_structure(3, 3))

        target = out[sl]
        target[filled & (local == 0)] = lab

    return out


def shrink_labels_global(labels, size=3):
    labels = np.asarray(labels)

    lo = minimum_filter(labels, size=size)
    hi = maximum_filter(labels, size=size)

    # Keep voxel only if its entire neighborhood has the same label
    keep = (labels > 0) & (lo == labels) & (hi == labels)

    return labels * keep


def shrink_labels(labels, distance=1, spacing=None):
    labels = np.asarray(labels)

    # Distance from each foreground voxel to background
    dist = distance_transform_edt(labels > 0, sampling=spacing)

    out = labels.copy()
    out[dist <= distance] = 0

    return out


def get_connected_labels(labels, radius, spacing=1.0):
    """
    Neighbors after expanding every label by `radius`.

    radius and spacing are in the same physical units.
    """

    import cc3d

    labels = np.asarray(labels)

    if np.isscalar(spacing):
        spacing = (float(spacing),) * labels.ndim

    expanded = expand_labels(
        labels,
        distance=radius,
        spacing=spacing,
    )

    connectivity = 8 if labels.ndim == 2 else 26

    edges = cc3d.region_graph(
        np.ascontiguousarray(expanded),
        connectivity=connectivity,
    )

    # ignore background if returned
    return {
        (int(i), int(j))
        for i, j in edges
        if i != 0 and j != 0
    }
