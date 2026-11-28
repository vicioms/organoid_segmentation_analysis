"""Channel-name translation and intensity normalization helpers.

Moved from the old top-level utils.py (full original in archive/custom_model/utils.py).
"""

import numpy as np
from skimage.exposure import match_histograms
from skimage.filters import gaussian


channels_config = [
    {'561' : 'Phalloidin' , '488 Sanika' : 'Her2', '405' : 'DAPI', '638 Sanika' : 'NaK'},
    {'561' : 'Phalloidin' , '488 Sanika' : 'Her2', '405' : 'DAPI', '638' : 'NaK'},
    {'488 Sanika' : 'Phalloidin' , '405' : 'DAPI', '638 Sanika' : 'NaK'},
    {'561' : 'Phalloidin' , '488 Sanika' : 'ZO1', '405' : 'DAPI', '638 Sanika' : 'NaK'},
    {'561' : 'Phalloidin' , '405' : 'DAPI', '638 Sanika' : 'NaK'},
    {'488 Sanika' : 'Phalloidin' ,'638 Sanika' : 'Her2', '405' : 'DAPI'},
    {'488 Sanika' : 'Phalloidin' , '405' : 'DAPI'},
]


def translate_config(channel_names):
    channels_config_base = channels_config
    channels_config_alt = []
    for config in channels_config_base:
        channels_config_alt.append({k.replace(' Sanika', ''): v for k, v in config.items()})
    for config in channels_config:
        if set(channel_names) == set(config.keys()):
            return [config[name] for name in channel_names]
    for config in channels_config_alt:
        if set(channel_names) == set(config.keys()):
            return [config[name] for name in channel_names]
    raise ValueError(f"Channel names {channel_names} do not match any known configuration.")


def illumination_linregress(z_slices, low_q, high_q, sigma_z):
    quantiles = np.quantile(z_slices, [low_q, high_q], axis=(1, 2))
    b_z = quantiles[0]
    a_z = quantiles[1] - quantiles[0]
    return gaussian(a_z, sigma=sigma_z), gaussian(b_z, sigma=sigma_z)


def histogram_matching_3d(image, quantile_reference=0.99):
    quantiles = np.quantile(
        image,
        quantile_reference,
        axis=(2, 3),
    )  # [C, Z]

    reference_index = np.argmax(quantiles, axis=1)  # [C]

    reference_images = image[
        np.arange(image.shape[0]),
        reference_index,
    ]  # [C, Y, X]

    matched_images = np.zeros_like(image)

    for z in range(image.shape[1]):
        matched_images[:, z] = match_histograms(
            image[:, z],
            reference_images,
            channel_axis=0
        )

    return matched_images
