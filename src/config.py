"""Global configuration, paths, and fixed random seeds for reproducibility."""

from pathlib import Path
import random
import numpy as np
import torch

RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

JOB_FAMILIES = [
    "Data Science",
    "Software Engineering",
    "DevOps & Cloud",
    "Cybersecurity",
    "Product Management",
    "Data Engineering",
    "Frontend & UI/UX",
]

CVS_PER_FAMILY = 60  # 420 total CVs across 7 families (>= 300 CVs, >= 6 families)
NUM_FEEDBACK_TEXTS = 400  # 300-500 feedback texts


def set_all_seeds(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
