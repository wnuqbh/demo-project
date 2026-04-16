import pandas as pd
from src.config import DATA_PATH


def load_dataset() -> pd.DataFrame:
    """Load the intrusion detection dataset."""
    return pd.read_csv(DATA_PATH)