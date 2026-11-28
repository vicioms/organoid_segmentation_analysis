import numpy as np
from cellpose import models, core, io, plot, dynamics, utils
from pathlib import Path
from tqdm import trange
import matplotlib.pyplot as plt
from natsort import natsorted
from skimage.color import label2rgb
from skimage.transform import resize, rescale
from scipy.ndimage import find_objects
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.segmentation import watershed
import torch
from scipy.spatial import cKDTree
import tifffile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from organoid_seg import paths
from organoid_seg.cellpose_seeding import nucleus_seeded_cellpose


#io.logger_setup() # run this to get printing of progress

#Check if colab notebook instance has GPU access
if core.use_gpu()==False:
  raise ImportError("No GPU access, change your runtime")

model = models.CellposeModel(gpu=True)

root = paths.PREDICTIONS_TDS
exclude_substrings = ["nuclei", "mask", "cells", "probabilities", "_dP", "_cellprob"]
files = [ file for file in root.rglob('*.tiff') if not any(substring in file.name for substring in exclude_substrings) ]

max_seed_distance = 15.0 # microns
cellprob_threshold = -2.0 
tile_norm_blocksize = 0
min_size = 300 # in spacing units
num_z_slices = 15 # for summary figure
overwrite = False
save_only_cellpose_output = False
use_composite_if_available = False
suffix = "_composite" if use_composite_if_available else ""
for file in natsorted(files):
    print(f"Processing {str(file)}")
    
    # files to save
    pic_save_file = file.parent / f"{file.stem}_cell_seg_summary_cellprob_threshold={cellprob_threshold:.2f}{suffix}.png"
    cellpose_dir = file.parent / f"cellpose/"
    cellpose_dir.mkdir(exist_ok=True, parents=True)
    cellprob_file = cellpose_dir / f"{file.stem}_cellprob{suffix}.tiff"
    dP_file = cellpose_dir / f"{file.stem}_dP{suffix}.tiff"

    # if we only care about saving the cellpose outputs, skip
    # if not, skip only if the summary figure already exists and we are not overwriting
    if not save_only_cellpose_output:
        if pic_save_file.exists() and not overwrite:
            print(f"Skipping {file.name} because summary figure already exists")
            continue

    if save_only_cellpose_output:
        if cellprob_file.exists() and dP_file.exists() and not overwrite:
            run_cellpose = False
        else:
            run_cellpose = True
    else:
        run_cellpose = True


    # load image and prepare for cellpose
    img = io.imread(file)
    img_input = np.zeros((3,) + img.shape[1:], dtype=img.dtype)
    if use_composite_if_available:
        if img.shape[0] >= 3:
            img_input[0, ...] = 0.5*(img[0] + img[2]) # phalloidin + nak stain
            print(f"Using composite image for {file.name}")
        else:
            img_input[0, ...] = img[0] # just phalloidin
            print(f"Using phalloidin image for {file.name}")
    else:
        img_input[0, ...] = img[0] # just phalloidin
        print(f"Using phalloidin image for {file.name}")
    img_input[1, ...] = img[1]

    # run cellpose
    if run_cellpose:
        try:

            _, flows, _ = model.eval(
                img_input,
                compute_masks=False,
                batch_size=32,
                normalize={"tile_norm_blocksize": tile_norm_blocksize},
                do_3D=True,
                z_axis=1,
                channel_axis=0
            )

            dP       = flows[1]
            cellprob = flows[2]



            tifffile.imwrite(str(cellprob_file), cellprob, metadata={'axes': 'ZYX'})
            tifffile.imwrite(str(dP_file), dP)

        except Exception as e:
            print(f"Skipping {file.name} because of (Cellpose) error: {e}")
            continue
    else:
        try:
            cellprob = io.imread(cellprob_file)
            dP = io.imread(dP_file)
        except Exception as e:
            print(f"Skipping {file.name} because of (Cellpose output loading) error: {e}")
            continue

    torch.cuda.empty_cache()

    if save_only_cellpose_output:
        continue

    cell_file = file.parent / f"{file.stem}_cells.tiff"
    nuclei_file = file.parent / f"{file.stem}_nuclei.tiff"

    if not cell_file.exists() and not nuclei_file.exists():
        print(f"Skipping {file.name} because neither cell nor nuclei mask found")
        continue
    try:
        #img_input = rescale(img_input, input_scale, anti_aliasing=True, channel_axis=0)
        if cell_file.exists():
            cells = io.imread(cell_file)
            colored_cells = label2rgb(cells, bg_label=0)
        else:
            cells = None
            colored_cells = None
        if nuclei_file.exists():
            nuclei = io.imread(nuclei_file)
            colored_nuclei = label2rgb(nuclei, bg_label=0)
        else:
            nuclei = None
            colored_nuclei = None

        if nuclei is None:
            print(f"Skipping {file.name} because nuclei mask not found")
            continue
    except Exception as e:
        print(f"Skipping {file.name} because of (cell/nuclei loading) error: {e}")
        continue

    min_z = img.shape[0]-1
    max_z = -1

    try:
        masks_watershed = watershed(
            -gaussian_filter(cellprob, sigma=1.0),
            markers=nuclei,
            mask = cellprob > cellprob_threshold
        )

        #colored_masks_watershed = label2rgb(masks_watershed, bg_label=0)

        masks_watershed_sums = np.sum(masks_watershed > 0, axis=(1,2))
        min_z = np.min(np.nonzero(masks_watershed_sums > 0))
        max_z = np.max(np.nonzero(masks_watershed_sums > 0))
    except Exception as e:
        print(f"Skipping {file.name} because of (watershed) error: {e}")
        continue

    try:
        masks_seeded = nucleus_seeded_cellpose(
            dP,
            cellprob,
            nuclei,
            cellprob_threshold=0.0,
            niter=200,
            spacing=(0.75, 0.75, 0.75),
            max_seed_distance=max_seed_distance,
            device=model.device,
        )

        #colored_masks_seeded = label2rgb(masks_seeded, bg_label=0)

        masks_seeded_sums = np.sum(masks_seeded > 0, axis=(1,2))
        min_z = np.min(np.nonzero(masks_seeded_sums > 0))
        max_z = np.max(np.nonzero(masks_seeded_sums > 0))
    except Exception as e:
        print(f"Skipping {file.name} because of (seeded masks) error: {e}")
        continue

    try:

        masks_native = dynamics.resize_and_compute_masks(
                    dP,
                    cellprob,
                    cellprob_threshold=cellprob_threshold,
                    niter=200,
                    min_size=min_size,
                    do_3D=True,
                    device=model.device)

        #colored_masks_native = label2rgb(masks_native, bg_label=0)

        masks_native_sums = np.sum(masks_native > 0, axis=(1,2))
        min_z = np.min(np.nonzero(masks_native_sums > 0))
        max_z = np.max(np.nonzero(masks_native_sums > 0))
    except Exception as e:
        print(f"Skipping {file.name} because of (native masks) error: {e}")
        continue

    torch.cuda.empty_cache()

    try:
        fig, axs =plt.subplots(nrows=4, ncols=num_z_slices, figsize=(4*num_z_slices, 16))
        for i in range(num_z_slices):
            z_idx = min_z + int(i * (max_z - min_z) / num_z_slices)
            z_idx = min(z_idx, img.shape[1]-1)
            z_idx = max(z_idx, 0)
            ax = axs[:, i]
            img0 = plot.image_to_rgb(img[[0,1], z_idx].copy())

            for mask_idx, (mask_name, masks) in enumerate(zip(["Watershed Cellpose", "Seeded", "Native", "Watershed (original)"], [masks_watershed, masks_seeded, masks_native, cells])):
                if masks is None:
                    continue
                outlines = utils.masks_to_outlines(masks[z_idx])
                outX, outY = np.nonzero(outlines)
                imgout= img0.copy()

                imgout[outX, outY] = np.array([255,75,75])
                ax[mask_idx].imshow(imgout)
                ax[mask_idx].set_title(f"{mask_name} (z={z_idx})")
        plt.savefig(pic_save_file)
        plt.close()
    except Exception as e:
        print(f"Skipping {file.name} because of (plotting) error: {e}")
        continue


