import pandas as pd
import numpy as np
import os
from config import CONFIG


def eda(input_path):
    df = pd.read_csv(input_path)
    print(f"hedef değişken dağılımı\n {df['species'].value_counts()}")

    skew_val = df.skew(numeric_only=True).sort_values(ascending=False)
    print(f"\nnumeric değerlerin çarpıklık oranları\n{skew_val}")


if __name__ == "__main__":
    eda(CONFIG["input_path"])
