import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

METADATA_KEY = b"multilabel_genus_cols"

BEE_FAMILIES = ["Apidae", "Andrenidae", "Colletidae", "Halictidae", "Megachilidae", "Melittidae"]


def build_multi_label_genus_dataset(
    parquet_path: Path | str = Path("data") / "processed" / "bees.parquet",
    grid_degrees: float = 0.5,
    min_genus_count: int = 20, #remove entries with plant genus that has less than 20 observations

) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:

    """
    Build multi-label plant genus targets.
    The bee can be on either side of the interaction, so the bee and plant
    columns are taken from whichever side holds the bee family.
    """
    df = pd.read_parquet(Path(parquet_path)).copy()

    #keep rows where exactly one side is a bee, and note which side it is
    src_is_bee = df["sourceTaxonFamilyName"].isin(BEE_FAMILIES)
    tgt_is_bee = df["targetTaxonFamilyName"].isin(BEE_FAMILIES)
    df = df[src_is_bee ^ tgt_is_bee].copy()
    src_is_bee = src_is_bee.loc[df.index]

    #take the bee columns from the bee side and the plant genus from the other side
    df["bee_species"] = df["sourceTaxonName"].where(src_is_bee, df["targetTaxonName"])
    df["bee_genus"] = df["sourceTaxonGenusName"].where(src_is_bee, df["targetTaxonGenusName"])
    df["bee_family"] = df["sourceTaxonFamilyName"].where(src_is_bee, df["targetTaxonFamilyName"])
    df["plant_genus"] = df["targetTaxonGenusName"].where(src_is_bee, df["sourceTaxonGenusName"])

    df = df.dropna(
        subset=["bee_species", "plant_genus", "eventDate", "decimalLatitude", "decimalLongitude"]
    )

    event_dt = pd.to_datetime(df["eventDate"], utc=True, errors="coerce") #format data feature into datetime object
    df = df.loc[event_dt.notna()].copy() #drop invalid dates
    df["month"] = event_dt.loc[df.index].dt.month.astype(int) #extract month from event date

    #format decimalLatitude and decimalLongitude into bins of grid_degrees to avoid floats
    df["lat_bin"] = (np.floor(df["decimalLatitude"] / grid_degrees) * grid_degrees).round(4)
    df["lon_bin"] = (np.floor(df["decimalLongitude"] / grid_degrees) * grid_degrees).round(4)

    #filter rare plant genera that have less than min_genus_count observations
    genus_counts = df["plant_genus"].value_counts()
    allowed_genera = genus_counts[genus_counts >= min_genus_count].index.tolist()
    df = df[df["plant_genus"].isin(allowed_genera)].copy()
    
    #groups the data by bee species, month, and lat/lon bins, and creates a multi-label matrix for plant genera
    group_cols = ["bee_species", "month", "lat_bin", "lon_bin"]
    grouped_lists = (
        df.groupby(group_cols, observed=True)["plant_genus"]
        .unique()
        .reset_index()
    )

    #Initializes Y as an all-0 DataFrame (uint8) with one row per group in grouped_lists and one column per plant genus.
    #Loops through each row's observed genera and sets those genus columns to 1
    label_cols = sorted(allowed_genera)
    Y = pd.DataFrame(0, index=grouped_lists.index, columns=label_cols, dtype=np.uint8)
    for idx, genera in enumerate(grouped_lists["plant_genus"]):
        Y.loc[idx, list(genera)] = 1

    bee_meta = (
        df[["bee_species", "bee_genus", "bee_family"]]
        .drop_duplicates(subset=["bee_species"])
    )
    X = grouped_lists[group_cols].merge(bee_meta, on="bee_species", how="left")
    X["num_target_genera"] = Y.sum(axis=1).values #num_target_genera (the count of 1s in each row)

    return X, Y, label_cols


def save_multi_label_parquet(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    label_cols: list[str],
    output_path: Path | str | None = None,
) -> Path:
    """Save X and Y with untouched column names in one Parquet file."""
    processed_dir = Path("data") / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    target_path = (
        processed_dir / "globi_multilabel.parquet"
        if output_path is None
        else Path(output_path)
    )

    multilabel_df = pd.concat(
        [X.reset_index(drop=True), Y[label_cols].reset_index(drop=True)],
        axis=1,
    )

    table = pa.Table.from_pandas(multilabel_df, preserve_index=False)
    existing_meta = dict(table.schema.metadata or {})
    existing_meta[METADATA_KEY] = json.dumps(label_cols).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)
    pq.write_table(table, target_path)

    print(
        f"Saved {len(multilabel_df):,} rows and {len(label_cols)} genus labels "
        f"to {target_path}"
    )
    return target_path

#The new file has 145,956 rows and 1210 genus labels (data\processed\globi_multilabel.parquet)

# def load_multilabel_parquet(
#     parquet_path: Path | str = Path("data") / "processed" / "globi_multilabel.parquet",
# ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
#     """Load X, Y, and label_cols without changing any column names."""
#     table = pq.read_table(Path(parquet_path))
#     raw_meta = (table.schema.metadata or {}).get(METADATA_KEY)
#     if raw_meta is None:
#         raise ValueError(f"Missing {METADATA_KEY!r} in {parquet_path}")

#     label_cols: list[str] = json.loads(raw_meta.decode("utf-8"))
#     df = table.to_pandas()

#     Y = df[label_cols].copy()
#     X = df.drop(columns=label_cols)

#     return X, Y, label_cols


if __name__ == "__main__":
    X, Y, label_cols = build_multi_label_genus_dataset()
    save_multi_label_parquet(X, Y, label_cols)