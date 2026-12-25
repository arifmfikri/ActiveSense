from pathlib import Path

RANDOM_SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_ROOT: Path = PROJECT_ROOT / "dataset" / "UCI_HAR"

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
OUTPUTS_FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_TABLES_DIR: Path = PROJECT_ROOT / "outputs" / "tables"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

INERTIAL_CHANNELS: tuple[str, ...] = (
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
)
