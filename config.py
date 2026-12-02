"""Central configuration for the RUL project (Stage 1 notebook and Stage 2 Flask app).

All paths are relative to the project root, so the project can be moved without edits.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports" / "figures"

TRAIN_FILE = DATA_RAW / "train_FD001.txt"
TEST_FILE = DATA_RAW / "test_FD001.txt"
RUL_FILE = DATA_RAW / "RUL_FD001.txt"

DATASET_SOURCE = {
    "name": "NASA C-MAPSS Turbofan Engine Degradation Simulation, subset FD001",
    "publisher": "NASA Ames Prognostics Center of Excellence (PCoE)",
    "url": "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data",
    "pcoe_repository": "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
    "citation": ("A. Saxena, K. Goebel, D. Simon, N. Eklund. Damage Propagation Modeling for Aircraft "
                 "Engine Run-to-Failure Simulation. PHM 2008."),
}

# ----------------------------------------------------------------------------- schema
ID_COLUMNS = ["engine_id", "cycle"]
SETTING_COLUMNS = [f"setting{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor{i}" for i in range(1, 22)]
ALL_COLUMNS = ID_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS          # 26 columns
CANDIDATE_FEATURES = SETTING_COLUMNS + SENSOR_COLUMNS                 # never includes RUL

# ----------------------------------------------------------------------------- experiment
SEED = 42
VALIDATION_FRACTION = 0.20          # share of TRAINING engines held out for validation
WINDOW_LENGTH = 30
PADDING_POLICY = "left-pad by repeating the engine's first available observation"

# Feature selection (fitted on the training-split engines only).
# A feature is dropped when its training standard deviation is below LOW_VARIANCE_STD
# after MinMax scaling to [0, 1], i.e. it barely moves relative to its own range,
# or when it has at most MAX_UNIQUE_FOR_CONSTANT distinct values.
LOW_VARIANCE_STD = 0.02
MAX_UNIQUE_FOR_CONSTANT = 2
EXCLUDE_OPERATIONAL_SETTINGS = True  # FD001 has one operating condition; settings are control noise

STAT_FEATURES = ["last", "mean", "std", "slope"]

# ----------------------------------------------------------------------------- maintenance rules
CRITICAL_THRESHOLD = 15             # predicted RUL <= 15 cycles
WARNING_THRESHOLD = 30              # 15 < predicted RUL <= 30 cycles
HEALTH_LABELS = ("CRITICAL", "WARNING", "NORMAL")

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "cnn_lstm": "CNN-LSTM",
    "gru": "GRU",
}
DEFAULT_MODEL = "cnn_lstm"
