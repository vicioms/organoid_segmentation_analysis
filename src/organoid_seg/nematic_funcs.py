"""Nematic shape coordinates from covariance matrices, and the matrix helpers used for whitening."""

import numpy as np


def extract_nematics_3d(
    covariance_matrices: np.ndarray,
    min_eig_ratio: float = 1e-10,
) -> tuple:
    """
    Extract 3D nematic shape coordinates from covariance matrices.

    The logarithmic shape coordinates are

        q_i = 0.5 * log(lambda_i)

    with their mean removed so that sum_i q_i = 0.

    Convention
    ----------
    Prolate:
        q = (-S/2 - T, -S/2 + T, S)

    Oblate:
        q = (S, -S/2 - T, -S/2 + T)

    Parameters
    ----------
    covariance_matrices : (..., 3, 3) array
        Symmetric covariance matrices.

    min_eig_ratio : float
        Matrices with

            lambda_min / lambda_max <= min_eig_ratio

        are considered degenerate and returned as NaN.

        Importantly, eigenvalues are NOT clipped before taking the log.
        This avoids artificial peaks in the nematic norm.

    Returns
    -------
    S : (...) array
    T : (...) array
    q_out : (..., 3) array
        Ordered traceless logarithmic eigenvalues.
    """

    covariance_matrices = np.asarray(
        covariance_matrices,
        dtype=float,
    )

    if covariance_matrices.shape[-2:] != (3, 3):
        raise ValueError(
            "The covariance matrices must be 3x3."
        )

    out_shape = covariance_matrices.shape[:-2]

    S = np.full(
        out_shape,
        np.nan,
        dtype=float,
    )

    T = np.full(
        out_shape,
        np.nan,
        dtype=float,
    )

    q_out = np.full(
        out_shape + (3,),
        np.nan,
        dtype=float,
    )

    # --------------------------------------------------
    # 1. Remove NaN / Inf matrices before diagonalization
    # --------------------------------------------------

    finite_mask = np.all(
        np.isfinite(covariance_matrices),
        axis=(-2, -1),
    )

    if not np.any(finite_mask):
        return S, T, q_out

    C = covariance_matrices[finite_mask]

    # --------------------------------------------------
    # 2. Explicit symmetrization
    # --------------------------------------------------

    C = 0.5 * (
        C + np.swapaxes(C, -1, -2)
    )

    # --------------------------------------------------
    # 3. Eigenvalues
    # --------------------------------------------------

    eigenvalues = np.linalg.eigvalsh(C)

    # eigvalsh gives ascending order:
    #
    # lambda_0 <= lambda_1 <= lambda_2

    lambda_min = eigenvalues[:, 0]
    lambda_max = eigenvalues[:, 2]

    # --------------------------------------------------
    # 4. Reject singular / nearly singular matrices
    # --------------------------------------------------
    #
    # NO eigenvalue clipping.
    #
    # A logarithmic shape tensor requires positive
    # definite covariance matrices.
    # --------------------------------------------------

    valid_mask = (
        np.isfinite(lambda_min)
        & np.isfinite(lambda_max)
        & (lambda_max > 0.0)
        & (lambda_min > 0.0)
        & (
            lambda_min / lambda_max
            > min_eig_ratio
        )
    )

    if not np.any(valid_mask):
        return S, T, q_out

    eig = eigenvalues[valid_mask]

    # --------------------------------------------------
    # 5. Logarithmic shape coordinates
    # --------------------------------------------------

    q_values = 0.5 * np.log(eig)

    # Remove isotropic size / volume contribution

    q_values -= np.mean(
        q_values,
        axis=-1,
        keepdims=True,
    )

    # --------------------------------------------------
    # 6. Identify prolate vs oblate branch
    # --------------------------------------------------
    #
    # q0 <= q1 <= q2
    #
    # prolate: positive extreme dominates
    # oblate:  negative extreme dominates
    # --------------------------------------------------

    prolate_mask = (
        q_values[:, 2]
        > np.abs(q_values[:, 0])
    )

    oblate_mask = ~prolate_mask

    S_valid = np.empty(
        q_values.shape[0],
        dtype=float,
    )

    T_valid = np.empty_like(S_valid)

    # --------------------------------------------------
    # Prolate:
    #
    # q = (-S/2 - T, -S/2 + T, S)
    # --------------------------------------------------

    S_valid[prolate_mask] = (
        q_values[prolate_mask, 2]
    )

    T_valid[prolate_mask] = 0.5 * (
        q_values[prolate_mask, 1]
        - q_values[prolate_mask, 0]
    )

    # --------------------------------------------------
    # Oblate:
    #
    # q = (S, -S/2 - T, -S/2 + T)
    #
    # Here S < 0.
    # --------------------------------------------------

    S_valid[oblate_mask] = (
        q_values[oblate_mask, 0]
    )

    T_valid[oblate_mask] = 0.5 * (
        q_values[oblate_mask, 2]
        - q_values[oblate_mask, 1]
    )

    # --------------------------------------------------
    # 7. Map valid values back to original batch
    # --------------------------------------------------

    finite_indices = np.flatnonzero(
        finite_mask.ravel()
    )

    valid_indices = finite_indices[
        valid_mask
    ]

    S.ravel()[valid_indices] = S_valid
    T.ravel()[valid_indices] = T_valid

    q_out.reshape(-1, 3)[valid_indices] = (
        q_values
    )

    return S, T, q_out


def symmetrize_matrix(A):
    """Numerically enforce symmetry on (..., d, d) matrices."""
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def matrix_rsqrt(C0, eps=1e-8, negative_tol=1e-8):
    """
    Robust inverse square root of a batch of symmetric PSD matrices.

    Parameters
    ----------
    C0 : np.ndarray
        Shape (..., d, d).

    eps : float
        Relative eigenvalue floor used for regularization.

    negative_tol : float
        Relative tolerance for accepting tiny negative eigenvalues caused
        by numerical noise.

    Returns
    -------
    out : np.ndarray
        Same shape as C0. Invalid matrices are returned as NaN matrices.
    """
    C0 = np.asarray(C0, dtype=float)

    if C0.ndim < 2 or C0.shape[-1] != C0.shape[-2]:
        raise ValueError("C0 must have shape (..., d, d).")

    out = np.full(C0.shape, np.nan, dtype=float)

    # ------------------------------------------------------------
    # Flatten batch dimensions to make masking easy
    # ------------------------------------------------------------
    d = C0.shape[-1]

    C_flat = C0.reshape(-1, d, d)
    out_flat = out.reshape(-1, d, d)

    # ------------------------------------------------------------
    # 1. Reject NaN / Inf matrices BEFORE eigh
    # ------------------------------------------------------------
    finite_mask = np.all(np.isfinite(C_flat), axis=(1, 2))

    if not np.any(finite_mask):
        return out

    finite_indices = np.flatnonzero(finite_mask)

    C_valid = C_flat[finite_mask]

    # ------------------------------------------------------------
    # 2. Enforce numerical symmetry
    # ------------------------------------------------------------
    C_valid = symmetrize_matrix(C_valid)

    # ------------------------------------------------------------
    # 3. Eigen-decomposition
    # ------------------------------------------------------------
    try:
        eigval, eigvec = np.linalg.eigh(C_valid)
    except np.linalg.LinAlgError:
        # Extremely defensive fallback: process matrices individually
        for idx, C in zip(finite_indices, C_valid):
            try:
                vals, vecs = np.linalg.eigh(C)
            except np.linalg.LinAlgError:
                continue

            scale = np.max(np.abs(vals))

            if not np.isfinite(scale) or scale <= 0:
                continue

            # Reject genuinely indefinite matrices
            if np.min(vals) < -negative_tol * scale:
                continue

            vals = np.maximum(vals, eps * scale)

            W = (
                vecs * vals[None, :] ** (-0.5)
            ) @ vecs.T

            out_flat[idx] = symmetrize_matrix(W)

        return out

    # ------------------------------------------------------------
    # 4. Determine matrix scale
    # ------------------------------------------------------------
    scale = np.max(np.abs(eigval), axis=-1)

    scale_valid = (
        np.isfinite(scale)
        & (scale > 0)
    )

    # ------------------------------------------------------------
    # 5. Reject genuinely indefinite matrices
    # ------------------------------------------------------------
    min_eig = np.min(eigval, axis=-1)

    psd_mask = (
        scale_valid
        & (min_eig >= -negative_tol * scale)
    )

    if not np.any(psd_mask):
        return out

    eigval_psd = eigval[psd_mask]
    eigvec_psd = eigvec[psd_mask]
    scale_psd = scale[psd_mask, None]

    # ------------------------------------------------------------
    # 6. Regularize tiny / zero modes
    # ------------------------------------------------------------
    eigval_psd = np.maximum(
        eigval_psd,
        eps * scale_psd
    )

    # ------------------------------------------------------------
    # 7. Build inverse square root
    # ------------------------------------------------------------
    W = (
        eigvec_psd
        * eigval_psd[..., None, :] ** (-0.5)
    ) @ np.swapaxes(eigvec_psd, -1, -2)

    W = symmetrize_matrix(W)

    target_indices = finite_indices[psd_mask]
    out_flat[target_indices] = W

    return out


def congruence_transform(W, C):
    """
    Compute W C W^T robustly and enforce numerical symmetry.

    Invalid entries naturally propagate as NaN.
    """
    Cw = (
        W
        @ C
        @ np.swapaxes(W, -1, -2)
    )

    return symmetrize_matrix(Cw)
