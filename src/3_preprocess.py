import pandas as pd
import os
from config import CONFIG
from sklearn.preprocessing import LabelEncoder

def preprocess(input_path, output_path):
    df = pd.read_csv(input_path)

    df['target'] = df['species'].map({"setosa": 0, "versicolor": 1, "virginica": 2})
    target_le = LabelEncoder()
    df['target'] = target_le.fit_transform(df['target'])


    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df

if __name__ == "__main__":
    preprocess(CONFIG["input_path"], CONFIG["output_path"])
    print(f"preprocess tamamlandı -> {CONFIG['output_path']}")
