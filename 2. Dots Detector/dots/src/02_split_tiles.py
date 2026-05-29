import os
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

META_CSV = os.path.join(PROJECT_DIR, "metadata", "tiles_index.csv")
IMAGES_DIR = os.path.join(PROJECT_DIR, "tiles", "images")
OUT_DIR = os.path.join(PROJECT_DIR, "splits")

os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(META_CSV):
    raise FileNotFoundError(f"No existe el archivo de metadata: {META_CSV}")

df = pd.read_csv(META_CSV)

# Rutas absolutas antiguas (p. ej. tras mover el repo) -> ruta actual del proyecto.
df["tile_path"] = df["tile_name"].apply(lambda name: os.path.join(IMAGES_DIR, name))

before = len(df)
df = df[df["tile_path"].apply(os.path.isfile)].copy()
dropped = before - len(df)
if dropped > 0:
    print(f"[WARN] Se omitieron {dropped} tiles sin imagen en {IMAGES_DIR}")

if len(df) == 0:
    raise FileNotFoundError(f"No hay tiles con imagen en: {IMAGES_DIR}")

df.to_csv(META_CSV, index=False)

required_cols = {"tile_name", "tile_path", "page_id"}
missing_cols = required_cols - set(df.columns)
if missing_cols:
    raise ValueError(f"Faltan columnas en tiles_index.csv: {missing_cols}")

pages = sorted(df["page_id"].dropna().unique())

if len(pages) < 3:
    raise ValueError(
        f"Se necesitan al menos 3 páginas distintas para crear train/val/test. "
        f"Actualmente hay {len(pages)} página(s): {pages}"
    )

train_pages, test_pages = train_test_split(
    pages,
    test_size=0.2,
    random_state=42
)

train_pages, val_pages = train_test_split(
    train_pages,
    test_size=0.25,   # 0.25 de 0.8 = 0.2 total
    random_state=42
)

splits = {
    "train": train_pages,
    "val": val_pages,
    "test": test_pages
}

print("BASE_DIR:", BASE_DIR)
print("PROJECT_DIR:", PROJECT_DIR)
print("META_CSV:", META_CSV)
print("OUT_DIR:", OUT_DIR)
print("Páginas encontradas:", pages)

for split_name, page_ids in splits.items():
    subset = df[df["page_id"].isin(page_ids)].copy()
    paths = subset["tile_path"].dropna().tolist()

    split_file = os.path.join(OUT_DIR, f"{split_name}.txt")
    with open(split_file, "w", encoding="utf-8") as f:
        f.write("\n".join(paths))

    print(f"{split_name}: {len(paths)} tiles | páginas: {list(page_ids)}")

summary_path = os.path.join(OUT_DIR, "split_summary.csv")
summary_rows = []

for split_name, page_ids in splits.items():
    subset = df[df["page_id"].isin(page_ids)]
    summary_rows.append({
        "split": split_name,
        "num_pages": len(page_ids),
        "num_tiles": len(subset),
        "pages": " | ".join(page_ids)
    })

pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
print(f"Resumen guardado en: {summary_path}")