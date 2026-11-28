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

from scipy import ndimage
from skimage.color import label2rgb

def extract_image_data(file, target_spacing, use_histogram_matching, match_low_q=0.01, match_high_q=0.90, match_sigma_z=1.0):
    image = BioImage(file)
    try:
        stainings = translate_config(image.channel_names)
    except ValueError as e:
        print(f"Stainings not found for {file.stem}. Channel names: {image.channel_names}. Error: {e}")
        return None, None, None
    physical_pixel_sizes = np.array([image.physical_pixel_sizes.Z, image.physical_pixel_sizes.Y, image.physical_pixel_sizes.X])
    image_data_raw = image.get_image_data("CZYX")
    image_data = rescale(image_data_raw, scale=physical_pixel_sizes / target_spacing, channel_axis=0, preserve_range=True, anti_aliasing=True)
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
    
    nak_channel_index = stainings.index('NaK') if 'NaK' in stainings else None
    phalloidin_channel_index = stainings.index('Phalloidin') if 'Phalloidin' in stainings else None
    nuclei_channel_index = stainings.index('DAPI') if 'DAPI' in stainings else None
    if phalloidin_channel_index is None or nuclei_channel_index is None:
        print(f"Phalloidin or DAPI channel not found for {file.stem}. Stainings: {stainings}")
        return None, None, None
    if nak_channel_index is not None:
        return image_data[[phalloidin_channel_index, nuclei_channel_index,nak_channel_index], :, :, :], low_vals[[phalloidin_channel_index, nuclei_channel_index,nak_channel_index]], high_vals[[phalloidin_channel_index, nuclei_channel_index,nak_channel_index]]
    else:
        return image_data[[phalloidin_channel_index, nuclei_channel_index], :, :, :], low_vals[[phalloidin_channel_index, nuclei_channel_index]], high_vals[[phalloidin_channel_index, nuclei_channel_index]]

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


masterlist = paths.HUMANGI_MASTERLIST
masterlist_df = pd.read_excel(masterlist)


pbar = tqdm(total=len(masterlist_df), desc="Processing masterlist")
target_spacing = 0.75
props = {
    "spacing": [target_spacing, target_spacing, target_spacing],
}
all_found_files = []
for _, row in masterlist_df.iterrows():
    pbar.update(1)
    if str(row['Errors']) != 'nan':
        continue
    if str(row['Location']) == 'nan':
        continue
    folder = Path(row['Location'].replace("\\", "/").replace("//cmcb-files/", "/data/biophys/pol_dye/"))
    folder = folder / row['FolderName']
    if not folder.exists():
        continue
    for file in folder.iterdir():
        if 'MaxIP' in file.name or file.suffix != '.nd2':
            continue
        all_found_files.append(file)
    for subfolder in folder.iterdir():
        if not subfolder.is_dir():
            continue
        for file in subfolder.iterdir():
            if 'MaxIP' in file.name or file.suffix != '.nd2':
                continue
            all_found_files.append(file)



reference_path = paths.HUMANGI_RAW
file_df = {"relative_folder" : [], "file_stem" : [], "file_path" : []}
for file in all_found_files:
    file_df["relative_folder"].append(str(file.parent.relative_to(reference_path)))
    file_df["file_stem"].append(file.stem)
    file_df["file_path"].append(str(file))
file_df = pd.DataFrame(file_df)
file_df = file_df.sort_values(by=['relative_folder', 'file_stem']).reset_index(drop=True)


save_root = paths.PREDICTIONS_HUMANGI
save_root.mkdir(parents=True, exist_ok=True)


overwrite = False
force_image_export = True

for relative_folder, file_group in file_df.groupby('relative_folder'):
    pbar = tqdm(total=len(file_group), desc=f"Processing {relative_folder}")
    save_path = save_root / relative_folder
    
    for _, file in file_group.iterrows():
        pbar.update(1)

        save_path.mkdir(parents=True, exist_ok=True)
        stem = file['file_stem']
        prediction_save_file = save_path / f"{stem}_mask.tiff"
        probabilities_save_file = save_path / f"{stem}_probabilities.tiff"
        x_save_file = save_path / f"{stem}.tiff"
        pic_save_file = save_path / f"{stem}_summary.png"

        all_files_exist = prediction_save_file.exists() and probabilities_save_file.exists() and x_save_file.exists() and pic_save_file.exists()

        
        if (not overwrite) and all_files_exist:
            if force_image_export:
                try:
                    x_full, low_vals, high_vals = extract_image_data(Path(file['file_path']), target_spacing=target_spacing, use_histogram_matching=False)
                    tifffile.imwrite(x_save_file, x_full.astype(np.float32), photometric='minisblack', metadata={'axes': 'CZYX'})
                except Exception as e:
                    print(f"Error occurred while exporting image data for {file['file_path']}: {e}")
            continue


        x_full, low_vals, high_vals = extract_image_data(Path(file['file_path']), target_spacing=target_spacing, use_histogram_matching=False)

        if x_full is None:
            continue
        try:
            if x_full.shape[0] == 3:
                x = x_full[[0, 1], :, :, :]
            else:
                x = x_full
            torch.cuda.empty_cache()
            prediction, probabilities = predictor.predict_single_npy_array(
                input_image=x,
                image_properties=props,
                segmentation_previous_stage=None,
                output_file_truncated=None,
                save_or_return_probabilities=True,
            )
        except Exception as e:
            print(f"Error occurred while processing {file['file_path']}: {e}")
            continue

        

        

        tifffile.imwrite(prediction_save_file, prediction.astype(np.uint8), photometric='minisblack', metadata={'axes': 'ZYX'})
        tifffile.imwrite(probabilities_save_file, probabilities[1].astype(np.float32), metadata={'axes': 'ZYX'})
        tifffile.imwrite(x_save_file, x_full.astype(np.float32), photometric='minisblack', metadata={'axes': 'CZYX'})

        labels = ndimage.label(prediction )[0]
        colored_labels = label2rgb(labels, bg_label=0)

        fig, axs = plt.subplots(ncols=5, figsize=(20, 5))
        axs[0].imshow(x_full[0].mean(axis=0), cmap='gray')
        axs[0].set_title('Phalloidin Channel')
        axs[1].imshow(x_full[1].mean(axis=0), cmap='gray')
        axs[1].set_title('Nuclei Channel')
        axs[2].imshow(colored_labels[colored_labels.shape[0]//2])
        axs[2].set_title('Colored Segmentation')
        axs[3].imshow(labels.max(axis=0), cmap='nipy_spectral')
        axs[3].set_title('Max Projection of Labels')
        axs[4].imshow( prediction.mean(axis=0), cmap='coolwarm')
        axs[4].set_title('Prediction')
        fig.suptitle(f"File: {stem}")
        plt.savefig(pic_save_file, bbox_inches='tight', dpi=300)
        plt.close()

