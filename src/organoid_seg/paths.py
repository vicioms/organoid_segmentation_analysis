"""Single source of truth for every path the pipeline reads or writes."""

from pathlib import Path

# --- inside this repo --------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
MODELS = REPO / "models"

ANNOTATIONS_TRAIN = DATA / "annotations" / "train_0.75"
ANNOTATIONS_EVAL = DATA / "annotations" / "eval_0.75"
NNUNET_RAW = DATA / "nnUNet_raw"
NNUNET_PREPROCESSED = DATA / "nnUNet_preprocessed"
NNUNET_RESULTS = MODELS / "nnUNet_results"          # only used when (re)training
PREDICTIONS_HUMANGI = DATA / "predictions" / "humangi"
PREDICTIONS_TDS = DATA / "predictions" / "tds"
VIEWS = DATA / "views"
SHAPE_ANALYSIS = DATA / "shape_analysis"
SHAPE_ANALYSIS_TDS = DATA / "shape_analysis_tds"
SHAPE_ANALYSIS_MESHES = DATA / "shape_analysis_meshes"
SHAPE_ANALYSIS_MESHES_TDS = DATA / "shape_analysis_meshes_tds"
DATAFRAMES = DATA / "dataframes"

# trained nnUNet model (dataset.json, plans.json, fold_0..fold_4/)
NNUNET_MODEL = MODELS / "nnunet_organoids_0.75"

# --- external raw data (outside the repo) ------------------------------------
POL_DYE = Path("/data/biophys/pol_dye")
HUMANGI_RAW = POL_DYE / "pol_dye_humangi" / "Sanika" / "RawData"
HUMANGI_MASTERLIST = HUMANGI_RAW / "SJ_Imaging_masterlist.xlsx"
TDS_IMAGES = POL_DYE / "pol_dye_tds" / "ImagingData"
TDS_NUCLEI = POL_DYE / "pol_dye_tds" / "Nuclei" / "Segmentations"
TDS_GT_ANNOTATIONS = POL_DYE / "pol_dye_tds" / "Organoids" / "Organoid_GT_Annotation"
OMERO_TRAIN = POL_DYE / "OMERO" / "Segmentation training dataset"
