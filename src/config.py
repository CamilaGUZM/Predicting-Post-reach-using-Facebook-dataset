"""Paths and constants shared by all modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
DATA_FILE = DATA_DIR / "dataset_Facebook.csv"

TARGET = "Lifetime Post Total Reach"
FEATURES = ["Page total likes", "Type", "Category", "Post Month", "Post Weekday", "Post Hour", "Paid"]
CAT_NAMES = {1: "Action", 2: "Product", 3: "Inspiration"}

FEATURE_SETS = {
    "Audience only":   ["Page total likes"],
    "Audience + Paid": ["Page total likes", "Paid"],
    "Full, no Paid":   ["Page total likes", "Type", "Category", "Post Weekday", "Post Hour"],
    "Full, with Paid": ["Page total likes", "Type", "Category", "Post Weekday", "Post Hour", "Paid"],
}
FULL_SETS = ["Full, no Paid", "Full, with Paid"]
NUMERIC = ["Page total likes", "Post Hour"]
CATEGORICAL = ["Type", "Category", "Post Weekday", "Paid"]
