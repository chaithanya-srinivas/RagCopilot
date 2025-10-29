import pandas as pd
from pathlib import Path

data_dir = Path("data")
out_dir = data_dir / "_tables"
out_dir.mkdir(exist_ok=True)

for csv_path in data_dir.glob("*.csv"):
    df = pd.read_csv(csv_path)
    lines = []
    lines.append(f"TABLE: {csv_path.name}")
    lines.append(f"ROWS: {len(df)}")
    lines.append("COLUMNS:")
    for c in df.columns:
        dtype = str(df[c].dtype)
        sample = ", ".join(map(str, df[c].dropna().unique()[:5]))
        lines.append(f"  - {c} (dtype={dtype}; sample={sample})")
    # small categorical peek
    for c in df.columns:
        if df[c].nunique() <= 10:
            vc = df[c].value_counts().to_dict()
            lines.append(f"VALUES[{c}]: {vc}")
    # first few rows
    lines.append("HEAD(3):")
    lines.append(df.head(3).to_csv(index=False))
    note_path = out_dir / f"{csv_path.stem}__schema.txt"
    note_path.write_text("\n".join(lines))
    print("Wrote", note_path)
