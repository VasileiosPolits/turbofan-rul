"""Loading and labeling the C-MAPSS FD001 data."""

from pathlib import Path

import pandas as pd

INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = [
    f"setting_{i}" for i in range(1, 4)
]  # naming the columns that have the operational settings shown in columns 3-5
SENSOR_COLS = [
    f"s_{i}" for i in range(1, 22)
]  # naming the comlumns that have the sensor measurments shown in columns 6-26
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

RUL_CAP = 125


def load_raw(path: Path) -> pd.DataFrame:
    """Read one whitespace-separated C-MAPSS file into a DataFrame."""
    return pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLS)


def add_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Add a 'rul' column: cycles left until each engine's final cycle."""
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    rul = max_cycle - df["cycle"]
    if cap is not None:
        rul = rul.clip(upper=cap)
    return df.assign(rul=rul)
