"""Rewrite data/predictions/tds/**/<stem>_nuclei.tiff from the correctly matched nuclei segmentation.

nnunet_predict_tds.py used to save nuclei_files[0] (the first nuclei file of the whole
dataset) for every field of view, cast to uint8. This script fixes the existing outputs
without re-running nnUNet: for every field of view with an existing <stem>_mask.tiff it
loads the matched nuclei segmentation, resizes it (nearest neighbour) to the mask shape
and saves it as uint16.

Usage (CPU is fine):
    python scripts/regenerate_tds_nuclei.py --dry-run   # list what would be written
    python scripts/regenerate_tds_nuclei.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile
from bioio import BioImage
from bioio_tifffile import Reader as TiffReader
from skimage.transform import resize
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from organoid_seg import paths
from organoid_seg.tds_files import GROUP_KEYS, build_tds_file_table, channel_row, save_location

TARGET_SPACING = 0.75


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="only print what would be written")
    args = parser.parse_args()

    image_path, save_root = paths.TDS_IMAGES, paths.PREDICTIONS_TDS
    df = build_tds_file_table(image_path, paths.TDS_NUCLEI)

    written, skipped, failed = 0, 0, 0
    pbar = tqdm(df.groupby(GROUP_KEYS))
    for _, group in pbar:
        nuclei_row = channel_row(group, 'nuclei')
        if nuclei_row is None or channel_row(group, 'phalloidin') is None:
            skipped += 1
            continue
        save_dir, save_stem = save_location(group, image_path, save_root)
        mask_file = save_dir / f"{save_stem}_mask.tiff"
        out_file = save_dir / f"{save_stem}_nuclei.tiff"
        if not mask_file.exists():
            skipped += 1
            continue

        nuclei_file = nuclei_row['nuclei_file']
        if args.dry_run:
            print(f"{out_file.relative_to(save_root)}  <-  {Path(nuclei_file).name}")
            written += 1
            continue

        try:
            with tifffile.TiffFile(mask_file) as tf:
                target_shape = tf.series[0].shape  # ZYX
            nuclei_labels = BioImage(nuclei_file, reader=TiffReader).get_image_data("CZYX")[0]
            nuclei_labels = resize(nuclei_labels, target_shape, order=0, preserve_range=True,
                                   anti_aliasing=False).astype(np.uint16)
            tifffile.imwrite(out_file, nuclei_labels, photometric='minisblack',
                             metadata={'axes': 'ZYX', 'spacing': [TARGET_SPACING] * 3})
            written += 1
        except Exception as e:
            print(f"FAILED {save_stem}: {e}")
            failed += 1

    verb = "would write" if args.dry_run else "wrote"
    print(f"{verb} {written}, skipped {skipped} (no prediction / missing channel), failed {failed}")


if __name__ == "__main__":
    main()
