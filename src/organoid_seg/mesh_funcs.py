"""Per-label surface meshes: extraction, mesh statistics, saving and GLB export.

Meshes are dicts {"verts", "faces", "normals", "values"} in global physical
coordinates (ZYX order); `label_meshes` returns {label: mesh}.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter
from skimage.measure import marching_cubes

from .stats_funcs import as_channel_last, as_spacing_array


# ============================================================
# Extraction
# ============================================================

def mesh_padding(spacing_array, sdf_sigma=0.0):
    """Voxels of zero padding around a crop: closes border meshes and keeps the blur off the crop edge."""
    return 2 + int(np.ceil(3.0 * sdf_sigma / np.min(spacing_array)))


def label_mesh(mask, spacing, sdf_sigma=0.0, taubin_iterations=10):
    """
    Closed surface mesh of a (padded) boolean mask.

    Signed distance from two EDTs (positive outside, negative inside),
    optional Gaussian blur of it (sdf_sigma, physical units, 0 = off),
    marching cubes at level 0, optional Taubin smoothing (trimesh defaults;
    each iteration is one shrink or one dilate step).

    Returns verts (local physical coordinates), faces, vertex normals.
    """
    spacing = np.asarray(spacing, dtype=float)
    sdf = (
        distance_transform_edt(~mask, sampling=spacing)
        - distance_transform_edt(mask, sampling=spacing)
    )
    if sdf_sigma > 0:
        sdf = gaussian_filter(sdf, sigma=sdf_sigma / spacing)

    # -sdf: inside positive, same convention as the old binary-mask call
    verts, faces, normals, _ = marching_cubes(
        -sdf,
        level=0.0,
        spacing=spacing,
        allow_degenerate=False,
    )

    if taubin_iterations > 0:
        import trimesh

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        trimesh.smoothing.filter_taubin(mesh, iterations=taubin_iterations)
        verts = np.asarray(mesh.vertices)
        normals = np.asarray(mesh.vertex_normals)

    return verts, faces, normals


def label_meshes(
    labels,
    intensity,
    spacing=None,
    sdf_sigma=0.0,
    taubin_iterations=10,
    orient=True,
    objects=None,
):
    """
    One closed mesh per label of a 3D label image, with intensity sampled at the vertices.

    intensity: labels.shape or labels.shape + (C,); "values" are (n_verts, C).
    objects: scipy.ndimage.find_objects(labels), if already computed
    (e.g. shared with stats_funcs.label_statistics).
    Returns {label: {"verts", "faces", "normals", "values"}}.
    """
    labels = np.asarray(labels)
    if labels.ndim != 3:
        raise ValueError("label_meshes needs a 3D label image.")
    intensity = as_channel_last(intensity, labels)
    spacing_array = as_spacing_array(spacing, labels.ndim)
    pad = mesh_padding(spacing_array, sdf_sigma)

    if objects is None:
        objects = find_objects(labels)

    meshes = {}

    for index, slices in enumerate(objects):

        if slices is None:
            continue

        label = index + 1

        # ------------------------------------------------
        # Crop + zero padding: every mesh is closed, also
        # for objects touching the image border
        # ------------------------------------------------

        mask = labels[slices] == label
        padded_mask = np.pad(mask, pad, mode="constant", constant_values=False)

        # real neighbouring intensity where available,
        # edge-padded only beyond the image border
        grow_lo = [min(pad, slc.start) for slc in slices]
        grow_hi = [min(pad, labels.shape[d] - slc.stop) for d, slc in enumerate(slices)]
        grown_slices = tuple(
            slice(slc.start - lo, slc.stop + hi)
            for slc, lo, hi in zip(slices, grow_lo, grow_hi)
        )
        padded_intensity = np.pad(
            intensity[grown_slices],
            [(pad - lo, pad - hi) for lo, hi in zip(grow_lo, grow_hi)] + [(0, 0)],
            mode="edge",
        )

        # ------------------------------------------------
        # Signed distance (two EDTs) -> marching cubes -> Taubin
        # ------------------------------------------------

        verts, faces, normals = label_mesh(
            padded_mask,
            spacing_array,
            sdf_sigma=sdf_sigma,
            taubin_iterations=taubin_iterations,
        )

        # ------------------------------------------------
        # Interpolate intensity onto the (smoothed) vertices
        # (verts are still local to the padded crop here)
        # ------------------------------------------------

        grid = tuple(
            np.arange(size, dtype=float) * spacing_array[dim]
            for dim, size in enumerate(padded_mask.shape)
        )

        interpolator = RegularGridInterpolator(
            grid,
            padded_intensity,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )

        values = interpolator(verts)

        # ------------------------------------------------
        # Translate vertices into global coordinates
        # ------------------------------------------------

        verts = verts + (
            np.array([slc.start - pad for slc in slices], dtype=float)
            * spacing_array
        )[None, :]

        # ------------------------------------------------
        # Optional face orientation (meshes are closed,
        # so the signed volume is meaningful)
        # ------------------------------------------------

        if orient:
            v0 = verts[faces[:, 0]]
            v1 = verts[faces[:, 1]]
            v2 = verts[faces[:, 2]]
            signed_volume = np.einsum("ij,ij->", np.cross(v0, v1), v2) / 6.0
            if signed_volume < 0:
                faces = faces[:, [0, 2, 1]]
                normals = -normals

        meshes[label] = {
            "verts": verts,
            "faces": faces,
            "normals": normals,
            "values": values,
        }

    return meshes


# ============================================================
# Statistics
# ============================================================

def mesh_stats(meshes, int_dtype=np.int32, float_dtype=np.float32):
    """trimesh volume / area / integral mean curvature / watertightness per label (for np.savez)."""
    import trimesh

    labels = np.array(sorted(list(meshes.keys())), dtype=int_dtype)
    volumes = np.zeros(len(labels), dtype=float_dtype)
    surface_areas = np.zeros(len(labels), dtype=float_dtype)
    integral_mean_curvatures = np.zeros(len(labels), dtype=float_dtype)
    is_watertights = np.zeros(len(labels), dtype=bool)
    centroids = np.zeros((len(labels), 3), dtype=float_dtype)
    center_of_masses = np.zeros((len(labels), 3), dtype=float_dtype)

    for label_idx, label in enumerate(labels):
        mesh = trimesh.Trimesh(vertices=meshes[label]['verts'], faces=meshes[label]['faces'], process=False)
        surface_areas[label_idx] = mesh.area
        volumes[label_idx] = mesh.volume
        integral_mean_curvatures[label_idx] = mesh.integral_mean_curvature
        centroids[label_idx] = mesh.centroid
        center_of_masses[label_idx] = mesh.center_mass
        is_watertights[label_idx] = mesh.is_watertight

    return {
        'labels': labels,
        'centroids': centroids,
        'center_of_masses': center_of_masses,
        'volumes': volumes,
        'surface_areas': surface_areas,
        'integral_mean_curvatures': integral_mean_curvatures,
        'is_watertights': is_watertights
    }


# ============================================================
# Saving / export
# ============================================================

def save_meshes_npz(meshes, file_name, v_dtype=np.float32, f_dtype=np.int32):
    """
    All meshes of one image in a single compressed npz (concatenated + offsets):
    vertices of mesh i = verts[v_offsets[i]:v_offsets[i+1]], same for faces / values.
    """
    labels = np.array(sorted(meshes.keys()), dtype=f_dtype)

    has_values = all("values" in meshes[label] for label in labels)

    all_verts = [np.zeros((0, 3), dtype=v_dtype)]
    all_faces = [np.zeros((0, 3), dtype=f_dtype)]
    all_values = []

    v_counts = []
    f_counts = []

    for label in labels:
        mesh = meshes[label]

        verts = np.asarray(mesh["verts"], dtype=v_dtype)
        faces = np.asarray(mesh["faces"], dtype=f_dtype)

        all_verts.append(verts)
        all_faces.append(faces)

        v_counts.append(len(verts))
        f_counts.append(len(faces))

        if has_values:
            values = np.asarray(mesh["values"], dtype=v_dtype)

            if len(values) != len(verts):
                raise ValueError(
                    f"Label {label}: "
                    f"{len(values)} values for {len(verts)} vertices"
                )

            all_values.append(values)

    all_verts = np.concatenate(all_verts, axis=0)
    all_faces = np.concatenate(all_faces, axis=0)

    v_counts = np.asarray(v_counts, dtype=f_dtype)
    f_counts = np.asarray(f_counts, dtype=f_dtype)

    v_offsets = np.concatenate([[0], np.cumsum(v_counts)])
    f_offsets = np.concatenate([[0], np.cumsum(f_counts)])

    data = {
        "labels": labels,
        "verts": all_verts,
        "faces": all_faces,
        "v_counts": v_counts,
        "f_counts": f_counts,
        "v_offsets": v_offsets,
        "f_offsets": f_offsets,
    }

    if has_values and all_values:
        data["values"] = np.concatenate(all_values, axis=0)

    np.savez_compressed(file_name, **data)


def export_mesh_scene(filename, meshes):
    """GLB scene, one coloured (PBR material) node per label."""
    import seaborn as sns
    import trimesh

    scene = trimesh.Scene()
    labels = list(meshes.keys())

    palette = sns.hls_palette(
        len(labels),
        l=0.55,
        s=0.9
    )

    for label, color in zip(labels, palette):
        mesh = trimesh.Trimesh(
            vertices=meshes[label]['verts'],
            faces=meshes[label]['faces'],
            process=False
        )

        rgba = (np.array([*color, 1.0]) * 255).astype(np.uint8)

        material = trimesh.visual.material.PBRMaterial(
            name=str(label),
            baseColorFactor=rgba,
            metallicFactor=0.0,
            roughnessFactor=0.8,
            doubleSided=True
        )

        mesh.visual = trimesh.visual.TextureVisuals(
            uv=np.zeros((len(mesh.vertices), 2)),
            material=material
        )

        scene.add_geometry(
            mesh,
            node_name=str(label),
            geom_name=str(label)
        )

    scene.export(filename, file_type="glb")


def export_mesh_scene_with_values(
    filename,
    meshes,
    quantity=0,
    cmap="turbo",
    vmin=None,
    vmax=None,
):
    """
    Scene with per-vertex colours from mesh["values"][:, quantity].

    cmap: any matplotlib colormap. vmin/vmax: global limits, default robust 1-99 percentile.
    """
    import matplotlib
    import trimesh

    all_values = np.concatenate([
        np.asarray(meshes[label]["values"])[:, quantity]
        for label in meshes
    ])

    if vmin is None:
        vmin = np.nanpercentile(all_values, 1)

    if vmax is None:
        vmax = np.nanpercentile(all_values, 99)

    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap_fn = matplotlib.colormaps[cmap]

    scene = trimesh.Scene()

    for label in meshes:
        verts = np.asarray(meshes[label]["verts"])
        faces = np.asarray(meshes[label]["faces"])
        values = np.asarray(meshes[label]["values"])[:, quantity]

        if len(values) != len(verts):
            raise ValueError(
                f"{label}: {len(values)} values "
                f"for {len(verts)} vertices"
            )

        mesh = trimesh.Trimesh(
            vertices=verts,
            faces=faces,
            process=False,
        )

        mesh.visual.vertex_colors = (255 * cmap_fn(norm(values))).astype(np.uint8)

        scene.add_geometry(
            mesh,
            node_name=f"{label}",
            geom_name=f"{label}",
        )

    scene.export(filename)
