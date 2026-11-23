import pandas as pd

for filename in ['Client.csv', 'Record.csv']:
    print("=" * 60)
    print(f"FILE: {filename}")
    df = pd.read_csv(filename, nrows=1000)
    print(f"Columns count: {len(df.columns)}")
    print("\nColumn Name | Dtype | Sample Values")
    print("-" * 60)
    for col in df.columns:
        samples = df[col].dropna().unique()[:3].tolist()
        print(f"{col} | {df[col].dtype} | {samples}")