
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.preprocessing import StandardScaler

METADATA_KEY = b"multilabel_genus_cols"

BATCH_RANGES = {
    1: (2000, 2017),
    2: (2018, 2021),
    3: (2022, 2023),
    4: (2024, 2024),
    5: (2025, 2025),
}

previous_interactions = set()


def build_multi_label_genus_dataset(
    parquet_path: Path | str = Path("data") / "processed" / "bees.parquet",
    grid_degrees: float = 0.5,
    min_genus_count: int = 20,
) -> tuple[dict, list[str]]:

    """
    Build multi-label plant genus targets assuming:
      - source* columns = bee
      - target* columns = plant
    """

    global previous_interactions
    previous_interactions.clear()

    df = pd.read_parquet(Path(parquet_path)).copy()

    df["bee_species"] = df["sourceTaxonName"]
    df["bee_genus"] = df["sourceTaxonGenusName"]
    df["bee_family"] = df["sourceTaxonFamilyName"]
    df["plant_genus"] = df["targetTaxonGenusName"]

    df = df.dropna(
        subset=[
            "bee_species",
            "plant_genus",
            "eventDate",
            "decimalLatitude",
            "decimalLongitude",
        ]
    )

    event_dt = pd.to_datetime(df["eventDate"], utc=True, errors="coerce")
    df = df.loc[event_dt.notna()].copy()
    df["eventDate"] = event_dt.loc[df.index]
    df["year"] = df["eventDate"].dt.year.astype(int)
    df["month"] = df["eventDate"].dt.month.astype(int)

    # Format latitude and longitude into grid bins.
    df["lat_bin"] = (
        np.floor(df["decimalLatitude"] / grid_degrees) * grid_degrees
    ).round(4)

    df["lon_bin"] = (
        np.floor(df["decimalLongitude"] / grid_degrees) * grid_degrees
    ).round(4)

    # Filter rare plant genera using the entire dataset.
    genus_counts = df["plant_genus"].value_counts()
    allowed_genera = sorted(
        genus_counts[genus_counts >= min_genus_count].index.tolist()
    )

    df = df[df["plant_genus"].isin(allowed_genera)].copy()

    # --------------------------------------------------------
    # CATEGORICAL ENCODING
    # --------------------------------------------------------

    # Encode bee taxonomy using consistent integer IDs.
    # Reserve 0 for unknown/unseen categories.
    # Original categorical columns are preserved.

    encoding_maps = {}

    categorical_columns = [
        "bee_species",
        "bee_genus",
        "bee_family",
    ]

    for col in categorical_columns:

        values = df[col].astype("string").fillna("UNKNOWN")

        categories = sorted(values.unique().tolist())

        mapping = {
            category: index + 1
            for index, category in enumerate(categories)
        }

        encoding_maps[col] = mapping

        df[f"{col}_id"] = (
            values.map(mapping)
            .fillna(0)
            .astype("int32")
        )

        print(f"{col}: {len(mapping)} categories")

    # Save plant genus label mapping.
    # The multi-hot target matrix continues to use the original
    # plant genus names as its column names.

    encoding_maps["plant_genus"] = {
        genus: index
        for index, genus in enumerate(allowed_genera)
    }

    # Save categorical encoding mappings.
    processed_dir = Path("data") / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    with open(
        processed_dir / "categorical_encodings.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(encoding_maps, f, indent=4)

    # Create one multi-label dataset per temporal batch.
    batch_datasets = {}

    group_cols = ["bee_species", "month", "lat_bin", "lon_bin"]

    # Initialize geographic standardization.
    # Fit on Batch 1 and reuse the same scaler for subsequent batches.
    geo_scaler = StandardScaler()
    scaler_fitted = False

    for batch, (start_year, end_year) in BATCH_RANGES.items():

        batch_df = df[df["year"].between(start_year, end_year)].copy()

        # Group observations and collect unique plant genera.
        grouped_lists = (
            batch_df.groupby(group_cols, observed=True)["plant_genus"]
            .unique()
            .reset_index()
        )

        # Create multi-label target matrix using the global label vocabulary.
        Y = pd.DataFrame(
            0,
            index=grouped_lists.index,
            columns=allowed_genera,
            dtype=np.uint8,
        )

        for idx, genera in enumerate(grouped_lists["plant_genus"]):
            Y.loc[idx, list(genera)] = 1

        # Attach bee taxonomy metadata.
        bee_meta = (
            batch_df[
                [
                    "bee_species",
                    "bee_genus",
                    "bee_family",
                    "bee_species_id",
                    "bee_genus_id",
                    "bee_family_id",
                ]
            ]
            .drop_duplicates(subset=["bee_species"])
        )

        X = grouped_lists[group_cols].merge(
            bee_meta,
            on="bee_species",
            how="left",
            validate="many_to_one",
        )

        # Encode month as cyclical variables.
        # December and January are numerically close to each other.
        X["month_sin"] = np.sin(
            2 * np.pi * (X["month"] - 1) / 12
        )

        X["month_cos"] = np.cos(
            2 * np.pi * (X["month"] - 1) / 12
        )

        # Cyclical geographic encoding
        X["latitude"] = X["lat_bin"] / 90.0

        X["longitude_sin"] = np.sin(np.radians(X["lon_bin"]))
        X["longitude_cos"] = np.cos(np.radians(X["lon_bin"]))

        X["num_target_genera"] = Y.sum(axis=1).values

        batch_datasets[batch] = (X, Y)

        # print stats for each batch

        interactions = batch_df[
            ["bee_species", "plant_genus"]
        ].drop_duplicates()

        print(
            f"Batch {batch}: "
            f"{len(interactions):,} unique interactions, "
            f"{interactions['plant_genus'].nunique():,} plant genera"
        )

        current_interactions = set(
            zip(
                batch_df["bee_species"],
                batch_df["plant_genus"],
            )
        )

        new_interactions = current_interactions - previous_interactions
        recurring_interactions = current_interactions & previous_interactions

        print(f"New interactions: {len(new_interactions):,}")
        print(f"Recurring interactions: {len(recurring_interactions):,}")

        previous_interactions.update(current_interactions)

        # encode month as cyclical variables
        # Month encoding is now included in X above.

    return batch_datasets, allowed_genera


def save_multi_label_parquet(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    label_cols: list[str],
    output_path: Path | str,
) -> Path:

    """Save X and Y with shared label vocabulary and metadata."""

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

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
        f"Saved {len(multilabel_df):,} rows and "
        f"{len(label_cols)} genus labels to {target_path}"
    )

    return target_path


if __name__ == "__main__":

    batch_datasets, label_cols = build_multi_label_genus_dataset()

    processed_dir = Path("data") / "processed"

    for batch, (X, Y) in batch_datasets.items():

        start_year, end_year = BATCH_RANGES[batch]

        output_path = (
            processed_dir / f"globi_multilabel_batch_{batch}.parquet"
        )

        save_multi_label_parquet(
            X,
            Y,
            label_cols,
            output_path,
        )

        print(f"Batch {batch}: {start_year}-{end_year}")
