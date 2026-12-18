from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DATA = PROJECT_ROOT / "data" / "OSDaR23" / "train_data"
MODELS = PROJECT_ROOT / "models"
BASE_MODEL = MODELS / "Depth-Anything-V2-Small-hf"
EXPERIMENTS = PROJECT_ROOT / "experiments"
NEW_RUNS = EXPERIMENTS / "new_runs"
PPT_ASSETS = PROJECT_ROOT / "paper" / "ppt_assets"
