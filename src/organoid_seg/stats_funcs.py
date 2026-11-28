"""Per-label geometric / intensity-weighted moments and their npz packaging."""

import numpy as np
from scipy.ndimage import find_objects
from typing import Union


def as_spacing_array(spacing, num_dimensions):
    """Scalar / array / None -> validated float array of length num_dimensions."""
    if spacing is None:
        spacing_array = np.ones(num_dimensions, dtype=float)

    elif np.isscalar(spacing):
        spacing_array = np.full(
            num_dimensions,
            float(spacing),
            dtype=float,
        )

    else:
        spacing_array = np.asarray(spacing, dtype=float)

        if spacing_array.size != num_dimensions:
            raise ValueError(
                "Spacing must be a scalar or an array with the same "
                "number of elements as labels.ndim."
            )

    if np.any(~np.isfinite(spacing_array)) or np.any(spacing_array <= 0):
        raise ValueError("spacing must contain finite positive values.")

    return spacing_array


def as_channel_last(intensity, labels):
    """labels.shape -> labels.shape + (1,); check labels.shape + (C,)."""
    intensity = np.asarray(intensity)

    if intensity.shape == labels.shape:
        # Add an explicit channel dimension
        return intensity[..., None]

    if (
        intensity.ndim != labels.ndim + 1
        or intensity.shape[:-1] != labels.shape
    ):
        raise ValueError(
            "intensity must have shape labels.shape "
            "or labels.shape + (num_channels,)"
        )

    return intensity


def label_statistics(
    labels: np.ndarray,
    intensity: np.ndarray,
    spacing: Union[np.ndarray, float, None] = None,
    target_labels: np.ndarray = None,
    objects: list = None,
) -> dict:
    """
    Compute geometric and intensity-weighted statistics for each label.

    Parameters
    ----------
    labels : np.ndarray
        Labeled image of shape (N1, N2, ..., ND).
        Label 0 is assumed to be background.

    intensity : np.ndarray
        Intensity image.

        Supported shapes:
            labels.shape
        or
            labels.shape + (C,)

        where C is the number of channels.

    spacing : float or array-like, optional
        Physical voxel spacing. If scalar, the same spacing is used
        in every dimension.

    target_labels : np.ndarray, optional
        Additional label image from which overlap counts are extracted.

    objects : list, optional
        scipy.ndimage.find_objects(labels), if already computed
        (e.g. shared with mesh_funcs.label_meshes).

    Returns
    -------
    statistics_dict : dict
        Dictionary indexed by object label.

        Each entry contains:

            volume
            centroid
            covariance

            weighted_volume
            weighted_centroid
            weighted_covariance

            touches_border   (bounding box touches the image edge)

        Weighted quantities are channel-last.

        For channels whose intensity weights are non-finite, negative,
        or sum to zero, weighted quantities are returned as NaN.

    Meshes are computed separately: see mesh_funcs.label_meshes.
    """

    labels = np.asarray(labels)
    intensity = as_channel_last(intensity, labels)

    num_dimensions = labels.ndim
    num_channels = intensity.shape[-1]

    spacing_array = as_spacing_array(spacing, num_dimensions)
    voxel_volume = np.prod(spacing_array)

    # ------------------------------------------------------------
    # Target labels
    # ------------------------------------------------------------

    if target_labels is not None:
        target_labels = np.asarray(target_labels)

        if target_labels.shape != labels.shape:
            raise ValueError(
                "target_labels must have the same shape as labels."
            )

    # ------------------------------------------------------------
    # Find bounding boxes
    # ------------------------------------------------------------

    if objects is None:
        objects = find_objects(labels)

    statistics_dict = {}

    # ============================================================
    # Loop over objects
    # ============================================================

    for index, slices in enumerate(objects):

        if slices is None:
            continue

        label = index + 1

        # --------------------------------------------------------
        # Object mask
        # --------------------------------------------------------

        mask = labels[slices] == label

        n_voxels = np.count_nonzero(mask)

        if n_voxels == 0:
            continue

        # --------------------------------------------------------
        # Physical coordinates
        # --------------------------------------------------------
        #
        # Work only inside the bounding box rather than generating
        # coordinates for the entire image.
        #

        local_shape = mask.shape

        local_indices = np.indices(
            local_shape,
            dtype=float,
        )

        # Convert local bounding-box coordinates -> global indices
        for dim, slc in enumerate(slices):
            local_indices[dim] += slc.start

        # Convert voxel indices -> physical coordinates
        reshape_spacing = (
            (num_dimensions,)
            + (1,) * num_dimensions
        )

        physical_indices = (
            local_indices
            * spacing_array.reshape(reshape_spacing)
        )

        # X shape:
        #
        #     (number of voxels in object, D)
        #
        X = physical_indices[:, mask].T

        # ========================================================
        # Unweighted statistics
        # ========================================================

        volume = n_voxels * voxel_volume

        centroid = np.mean(X, axis=0)

        X_centered = X - centroid

        # Direct centered covariance:
        #
        # C = <(x-mu)(x-mu)^T>
        #
        # This is much more stable than
        #
        # <xx^T> - <x><x>^T
        #
        covariance = (
            X_centered.T @ X_centered
        ) / n_voxels

        # Remove microscopic floating-point asymmetry
        covariance = 0.5 * (
            covariance + covariance.T
        )

        # ========================================================
        # Intensity weighted statistics
        # ========================================================

        sliced_intensity = intensity[slices]

        # Important:
        #
        # Do NOT do
        #
        #     sliced_intensity * mask[..., None]
        #
        # because NaN * 0 == NaN.
        #
        # Select object voxels directly instead.
        #
        weights = sliced_intensity[mask]

        # weights:
        #     (N_voxels, C)

        weighted_volume = np.full(
            num_channels,
            np.nan,
            dtype=float,
        )

        weighted_centroid = np.full(
            (num_dimensions, num_channels),
            np.nan,
            dtype=float,
        )

        weighted_covariance = np.full(
            (
                num_dimensions,
                num_dimensions,
                num_channels,
            ),
            np.nan,
            dtype=float,
        )

        # --------------------------------------------------------
        # Channel-by-channel
        # --------------------------------------------------------

        for channel in range(num_channels):

            w = weights[:, channel]

            # ----------------------------------------------------
            # For a true weighted covariance, weights must be
            # finite and non-negative.
            #
            # Negative weights can produce genuinely indefinite
            # matrices.
            # ----------------------------------------------------

            if not np.all(np.isfinite(w)):
                continue

            if np.any(w < 0):
                continue

            W = np.sum(w)

            if not np.isfinite(W) or W <= 0:
                continue

            # Weighted centroid
            mu_w = np.sum(
                X * w[:, None],
                axis=0,
            ) / W

            dX = X - mu_w

            # Weighted centered covariance
            #
            # C_ij =
            #   sum_n w_n dx_{n,i} dx_{n,j} / sum_n w_n
            #
            C_w = np.einsum(
                "ni,nj,n->ij",
                dX,
                dX,
                w,
                optimize=True,
            ) / W

            # Remove tiny numerical asymmetry
            C_w = 0.5 * (
                C_w + C_w.T
            )

            weighted_volume[channel] = W * voxel_volume
            weighted_centroid[:, channel] = mu_w
            weighted_covariance[:, :, channel] = C_w

        # ========================================================
        # Target-label overlaps
        # ========================================================

        if target_labels is not None:

            target_values = target_labels[slices][mask]

            # Ignore background
            target_values = target_values[
                target_values != 0
            ]

            if target_values.size > 0:

                (
                    target_labels_unique,
                    target_labels_counts,
                ) = np.unique(
                    target_values,
                    return_counts=True,
                )

            else:

                target_labels_unique = np.array(
                    [],
                    dtype=target_labels.dtype,
                )

                target_labels_counts = np.array(
                    [],
                    dtype=int,
                )

        else:

            target_labels_unique = None
            target_labels_counts = None

        # ========================================================
        # Result
        # ========================================================

        result_dict = {
            "volume": volume,
            "centroid": centroid,
            "covariance": covariance,
            "weighted_volume": weighted_volume,
            "weighted_centroid": weighted_centroid,
            "weighted_covariance": weighted_covariance,
            # object cut by the field of view (its mesh gets a flat cap there)
            "touches_border": any(
                slc.start == 0 or slc.stop == labels.shape[d]
                for d, slc in enumerate(slices)
            ),
        }

        if target_labels_unique is not None:
            result_dict[
                "target_labels_unique"
            ] = target_labels_unique

            result_dict[
                "target_labels_counts"
            ] = target_labels_counts

        statistics_dict[label] = result_dict

    return statistics_dict


def package_stats(stats, float_dtype=np.float32, int_dtype=np.int32):
    """label_statistics output -> dict of arrays for np.savez."""
    labels = np.array(sorted(list(stats.keys())), dtype=int_dtype)
    centroids = np.array([ stats[label]['centroid'] for label in labels ], dtype=float_dtype)
    covariances = np.array([ stats[label]['covariance'] for label in labels ], dtype=float_dtype)
    weighted_centroids = np.array([ stats[label]['weighted_centroid'] for label in labels ], dtype=float_dtype)
    weighted_covariances = np.array([ stats[label]['weighted_covariance'] for label in labels ], dtype=float_dtype)
    volumes = np.array([ stats[label]['volume'] for label in labels ], dtype=float_dtype)
    touches_border = np.array([ stats[label]['touches_border'] for label in labels ], dtype=bool)
    packaged_stats_dict  = {
        'labels': labels,
        'centroids': centroids,
        'covariances': covariances,
        'weighted_centroids': weighted_centroids,
        'weighted_covariances': weighted_covariances,
        'volumes': volumes,
        'touches_border': touches_border
    }
    # (was stats[list(stats.keys())[0]], which raised IndexError on images with no objects)
    if stats and 'target_labels_unique' in next(iter(stats.values())):
        mapping_table = [np.zeros((0, 3), dtype=int_dtype)]
        for label in labels:
            mapped_to = stats[label]['target_labels_unique']
            mapped_counts = stats[label]['target_labels_counts']
            mapped_rows = np.zeros((len(mapped_to), 3), dtype=int_dtype)
            mapped_rows[:, 0] = label
            mapped_rows[:, 1] = mapped_to
            mapped_rows[:, 2] = mapped_counts
            mapping_table.append(mapped_rows)
        mapping_table = np.concatenate(mapping_table, axis=0)
        packaged_stats_dict['target_labels_mapping'] = mapping_table
    return packaged_stats_dict
