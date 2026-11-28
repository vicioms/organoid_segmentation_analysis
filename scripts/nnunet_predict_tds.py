import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.transform import resize, rescale
from bioio import BioImage
from bioio_tifffile import Reader as TiffReader
import tifffile
torch.cuda.empty_cache()

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

from tqdm.auto import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from organoid_seg import paths
from organoid_seg.preprocessing import translate_config, illumination_linregress
from organoid_seg.tds_files import TDS_CHANNELS, build_tds_file_table, save_location

from scipy import ndimage
from skimage.color import label2rgb


def extract_image_data(raw_image_data, physical_pixel_sizes, target_spacing, use_histogram_matching, match_low_q=0.01, match_high_q=0.90, match_sigma_z=1.0):
    image_data = rescale(raw_image_data, physical_pixel_sizes / target_spacing, anti_aliasing=True, channel_axis=0, preserve_range=True)
    low_vals, high_vals = None, None
    if use_histogram_matching:
        for c in range(image_data.shape[0]):
            a_z, b_z = illumination_linregress(image_data[c], low_q = match_low_q, high_q = match_high_q, sigma_z = match_sigma_z)    
            signal_corrected = (image_data[c] - b_z[:, np.newaxis, np.newaxis]) / a_z[:, np.newaxis, np.newaxis]
            sc_quantiles  = np.quantile(signal_corrected, [0.01, 0.99], axis=(0, 1, 2))
            signal_corrected = (signal_corrected - sc_quantiles[0])/(sc_quantiles[1] - sc_quantiles[0])
            signal_corrected = np.clip(signal_corrected, 0, 1)
            image_data[c] = signal_corrected
            low_vals = sc_quantiles[0]
            high_vals = sc_quantiles[1]
    else:        
        image_data_quantiles = np.quantile(image_data, [0.01, 0.99], axis=(1,2,3), keepdims=True)
        low_vals = image_data_quantiles[0]
        high_vals = image_data_quantiles[1]
        image_data = np.clip((image_data - image_data_quantiles[0]) / (image_data_quantiles[1] - image_data_quantiles[0]), 0, 1)
    
    return image_data, low_vals, high_vals


predictor = nnUNetPredictor(
    tile_step_size=0.5,
    use_gaussian=True,
    use_mirroring=True,
    perform_everything_on_device=True,
    device=torch.device("cuda", 0),
    verbose=False,
    verbose_preprocessing=False,
    allow_tqdm=True,
)

model_folder = paths.NNUNET_MODEL
predictor.initialize_from_trained_model_folder(
    model_folder,
    use_folds=(0,1,2,3,4),
    checkpoint_name="checkpoint_best.pth",
)

image_path = paths.TDS_IMAGES
nuclei_path = paths.TDS_NUCLEI
image_files_df = build_tds_file_table(image_path, nuclei_path)

tds_mapping = TDS_CHANNELS



z_spacing = 0.5
target_spacing = 0.75
props = {
    "spacing": [target_spacing, target_spacing, target_spacing],
}
save_root = paths.PREDICTIONS_TDS
save_root.mkdir(parents=True, exist_ok=True)
pbar = tqdm(image_files_df.groupby(['date', 'patient', 'tag_0', 'tag_1']))
for (date, patient, tag_0, tag_1), group in pbar:
    pbar.set_description(f"Processing date: {date}, patient: {patient}, tag_0: {tag_0}, tag_1: {tag_1}")

    # find files

    phalloidin_channel_file = group[group['tag_3'].str.contains(tds_mapping['phalloidin'])]
    if len(phalloidin_channel_file) == 0:
        pbar.set_description(f"No phalloidin channel file found for date: {date}, patient: {patient}, tag_0: {tag_0}, tag_1: {tag_1}. Skipping this group.")
        continue
    phalloidin_channel_file = phalloidin_channel_file.iloc[0]['file']
    nuclei_channel_file = group[group['tag_3'].str.contains(tds_mapping['nuclei'])]
    if len(nuclei_channel_file) == 0:
        pbar.set_description(f"No nuclei channel file found for date: {date}, patient: {patient}, tag_0: {tag_0}, tag_1: {tag_1}. Skipping this group.")
        continue
    nuclei_channel_file = nuclei_channel_file.iloc[0]['file']

    # load images and extract data

    try:

        nuclei_channel_info = BioImage(nuclei_channel_file, reader=TiffReader)
        phalloidin_channel_info = BioImage(phalloidin_channel_file, reader=TiffReader)
        physical_pixel_sizes = np.array([z_spacing, nuclei_channel_info.physical_pixel_sizes[1], nuclei_channel_info.physical_pixel_sizes[2]])

        raw_image_data = []
        raw_image_data.append(nuclei_channel_info.get_image_data("CZYX")[0])
        raw_image_data.append(phalloidin_channel_info.get_image_data("CZYX")[0])
        raw_image_data = np.array(raw_image_data)
    
        image_data, low_vals, high_vals = extract_image_data(raw_image_data, physical_pixel_sizes, target_spacing, use_histogram_matching=False)
    except Exception as e:
        pbar.set_description(f"Error processing images for date: {date}, patient: {patient}, tag_0: {tag_0}, tag_1: {tag_1}. Error: {e}. Skipping.")
        continue
    try:
        torch.cuda.empty_cache()
        prediction, probabilities = predictor.predict_single_npy_array(
            input_image=image_data,
            image_properties=props,
            segmentation_previous_stage=None,
            output_file_truncated=None,
            save_or_return_probabilities=True,
        )
    except Exception as e:
        pbar.set_description(f"Error making predictions for date: {date}, patient: {patient}, tag_0: {tag_0}, tag_1: {tag_1}. Error: {e}. Skipping.")
        continue

    save_path, save_stem = save_location(group, image_path, save_root)
    save_path.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(save_path / f"{save_stem}_mask.tiff", prediction.astype(np.uint8), photometric='minisblack', metadata={'axes': 'ZYX', 'spacing': [target_spacing, target_spacing, target_spacing]})
    tifffile.imwrite(save_path / f"{save_stem}_probabilities.tiff", probabilities[1].astype(np.float32), metadata={'axes': 'ZYX', 'spacing': [target_spacing, target_spacing, target_spacing]})
    tifffile.imwrite(save_path / f"{save_stem}.tiff", image_data.astype(np.float32), photometric='minisblack', metadata={'axes': 'CZYX', 'spacing': [target_spacing, target_spacing, target_spacing]})

    try:
        nuclei_file = group[group['tag_3'].str.contains(tds_mapping['nuclei'])]['nuclei_file'].iloc[0]
        # was nuclei_files[0] (first file of the dataset) and uint8 (labels >255 wrapped) -- fixed
        nuclei_labels = BioImage(nuclei_file, reader=TiffReader).get_image_data("CZYX")[0]
        nuclei_labels = resize(nuclei_labels, prediction.shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.uint16)
        tifffile.imwrite(save_path / f"{save_stem}_nuclei.tiff", nuclei_labels, photometric='minisblack', metadata={'axes': 'ZYX', 'spacing': [target_spacing, target_spacing, target_spacing]})
    except Exception as e:
        pbar.set_description(f"Error processing nuclei labels for date: {date}, patient: {patient}, tag_0: {tag_0}, tag_1: {tag_1}. Error: {e}. Skipping.")
        continue

    labels = ndimage.label(prediction )[0]
    colored_labels = label2rgb(labels, bg_label=0)
    fig, axs = plt.subplots(ncols=5, figsize=(20, 5))
    axs[0].imshow(image_data[0].mean(axis=0), cmap='gray')
    axs[0].set_title('Nuclei Channel')
    axs[1].imshow(image_data[1].mean(axis=0), cmap='gray')
    axs[1].set_title('Phalloidin Channel')
    axs[2].imshow(colored_labels[colored_labels.shape[0]//2])
    axs[2].set_title('Colored Segmentation')
    axs[3].imshow(labels.max(axis=0), cmap='nipy_spectral')
    axs[3].set_title('Max Projection of Labels')
    axs[4].imshow( prediction.mean(axis=0), cmap='coolwarm')
    axs[4].set_title('Prediction')
    fig.suptitle(f"File: {save_stem}")
    plt.savefig(save_path / f"{save_stem}_summary.png", bbox_inches='tight', dpi=300)
    plt.close()
    

    
    #junction_channel_file = group[group['tag_3'].str.contains(tds_mapping['junction'])]
    #if len(junction_channel_file) == 0:
    #    junction_channel_file = None
    #else:
    #    junction_channel_file = junction_channel_file.iloc[0]['file']
    #apical_channel_file = group[group['tag_3'].str.contains(tds_mapping['apical'])]
    #if len(apical_channel_file) == 0:
    #    apical_channel_file = None
    #else:
    #    apical_channel_file = apical_channel_file.iloc[0]['file']

    #if (junction_channel_file is None) or (apical_channel_file is None):
    #    continue

    #phalloidin_raw_image = BioImage(phalloidin_channel_file, reader=TiffReader).get_image_data("CZYX")[0]
    #nuclei_raw_image = BioImage(nuclei_channel_file, reader=TiffReader).get_image_data("CZYX")[0]
    #if junction_channel_file is not None:
    #    junction_raw_image = BioImage(junction_channel_file, reader=TiffReader).get_image_data("CZYX")[0]
    #else:
    #    junction_raw_image = None
    #if apical_channel_file is not None:
    #    apical_raw_image = BioImage(apical_channel_file, reader=TiffReader).get_image_data("CZYX")[0]
    #else:
    #    apical_raw_image = None

    #fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    #axs[0].imshow(phalloidin_raw_image.mean(axis=0), cmap='gray')
    #axs[0].set_title('Phalloidin')
    #axs[1].imshow(nuclei_raw_image.mean(axis=0), cmap='gray')
    #axs[1].set_title('Nuclei')
    #if junction_raw_image is not None:
    #    axs[2].imshow(junction_raw_image.mean(axis=0), cmap='gray')
    #    axs[2].set_title('Junction')
    #else:
    #    axs[2].set_title('Junction (not found)')
    #if apical_raw_image is not None:
    #    axs[3].imshow(apical_raw_image.mean(axis=0), cmap='gray')
    #    axs[3].set_title('Apical')
    #else:
    #    axs[3].set_title('Apical (not found)')
    #fig.suptitle(f"Date: {date}, Patient: {patient}, Tag 0: {tag_0}, Tag 1: {tag_1}")
    #plt.show()