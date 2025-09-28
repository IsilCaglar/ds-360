import pandas as pd
import seaborn as sns
import os

def download_iris():
    os.makedirs('data/raw', exist_ok=True)
    df = sns.load_dataset('iris')

    file_path = 'data/raw/iris.csv'  
    df.to_csv(file_path, index=False)

    print(f"veri seti indirildi : {file_path}")
    print(f"boyut: {df.shape}")
    print(df.dtypes,"\n")
    print("eksik değer var mı:", df.isnull().any())
    return df

if __name__ == "__main__" :
    download_iris()