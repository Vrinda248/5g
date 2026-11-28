import pandas as pd, pathlib, sys
root = pathlib.Path(sys.argv[1])
files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".csv", ".txt"})
print(len(files), "files")
for p in files[:5]:
    df = pd.read_csv(p)
    print("\n", p, df.shape)
    print(list(df.columns))
    print(df.head(3).to_string())