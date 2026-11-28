"""File discovery for the TDS dataset (one .tif per channel, nuclei segmented separately).

Image names look like  <date>_<prefix>_<patient>_<tag0>_<tag1>_<tag2>_<tag3>.tif
e.g. 20220502_TDSpdo_DD107_K05_F001_..._C01.tif, where tag3 carries the channel code.
Shared by scripts/nnunet_predict_tds.py and scripts/regenerate_tds_nuclei.py.
"""

from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

TDS_CHANNELS = {'nuclei': 'C01', 'phalloidin': 'C02', 'junction': 'C04', 'apical': 'C03'}
GROUP_KEYS = ['date', 'patient', 'tag_0', 'tag_1']


def build_tds_file_table(image_path: Path, nuclei_path: Path) -> pd.DataFrame:
    """One row per channel image that has a matching nuclei segmentation."""
    image_files = sorted(image_path.rglob("*.tif"))
    image_files = [f for f in image_files if "MaxProj" not in str(f)]
    nuclei_files = sorted(nuclei_path.rglob("*.tif"))
    nuclei_stems = [f.stem for f in nuclei_files]  # computed once, not per image
    matches = {}  # search_str -> matching nuclei files; the 4 channels of a field share it

    rows = []
    pbar = tqdm(image_files, desc="Matching TDS images to nuclei")
    for file in pbar:
        parts = file.stem.split("_")
        row = {
            "file": str(file.absolute()),
            "name": file.stem,
            "date": parts[0],
            "prefix": parts[1],
            "patient": parts[2],
            "tag_0": parts[3] if len(parts) > 3 else "",
            "tag_1": parts[4] if len(parts) > 4 else "",
            "tag_2": parts[5] if len(parts) > 5 else "",
            "tag_3": parts[6] if len(parts) > 6 else "",
        }
        search_str = f"{row['date']}_{row['prefix']}_{row['patient']}_{row['tag_0']}_{row['tag_1']}"
        if search_str not in matches:
            matches[search_str] = [f for f, s in zip(nuclei_files, nuclei_stems) if search_str in s]
        found = matches[search_str]
        if len(found) == 0:
            pbar.set_description(f"No matching nuclei file found for {file.stem}.")
            row["nuclei_file"] = None
        else:
            if len(found) > 1:
                pbar.set_description(f"Multiple matching nuclei files for {file.stem}. Using {found[0].stem}")
            row["nuclei_file"] = str(found[0].absolute())
        rows.append(row)

    df = pd.DataFrame(rows)
    return df[~df["nuclei_file"].isnull()].reset_index(drop=True)


def channel_row(group: pd.DataFrame, channel: str):
    """First row of `group` for the given channel name (see TDS_CHANNELS), or None."""
    rows = group[group['tag_3'].str.contains(TDS_CHANNELS[channel])]
    return None if len(rows) == 0 else rows.iloc[0]


def save_location(group: pd.DataFrame, image_path: Path, save_root: Path):
    """(save_dir, save_stem) for one field of view, mirroring the ImagingData folder layout."""
    phalloidin = channel_row(group, 'phalloidin')
    first = group.iloc[0]
    save_dir = save_root / Path(phalloidin['file']).parent.relative_to(image_path)
    save_stem = f"{first['date']}_{first['prefix']}_{first['patient']}_{first['tag_0']}_{first['tag_1']}"
    return save_dir, save_stem
