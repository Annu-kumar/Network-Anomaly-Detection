import os
import glob
import numpy as np
import pandas as pd

# ============================================================
# CIC-IDS2017 MEMORY-EFFICIENT DATA PREPARATION
# ============================================================

DATASET_DIR = "dataset/CICIDS2017"
OUTPUT_DIR = "results"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "cicids2017_processed.csv")

# Read the data in small pieces instead of loading everything
CHUNK_SIZE = 50_000

# Keep more BENIGN samples, but limit very large attack classes
MAX_BENIGN = 100_000
MAX_PER_ATTACK = 30_000

RANDOM_STATE = 42


def clean_label(label):
    """Clean label text."""
    if pd.isna(label):
        return "UNKNOWN"

    label = str(label).strip()

    # Remove unusual spaces
    label = " ".join(label.split())

    return label


def main():

    print("=" * 70)
    print("CIC-IDS2017 MEMORY-EFFICIENT DATA PREPARATION")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --------------------------------------------------------
    # Find CSV files
    # --------------------------------------------------------

    files = glob.glob(os.path.join(DATASET_DIR, "*.csv"))

    if not files:
        print("\nERROR: No CSV files found.")
        print("Check this folder:")
        print(DATASET_DIR)
        return

    print(f"\nCSV files found: {len(files)}")

    # --------------------------------------------------------
    # Store selected rows by class
    # --------------------------------------------------------

    class_data = {}

    total_rows_read = 0
    total_rows_cleaned = 0

    # --------------------------------------------------------
    # Process each CSV separately
    # --------------------------------------------------------

    for file_path in files:

        filename = os.path.basename(file_path)

        print("\n" + "-" * 70)
        print(f"Processing: {filename}")
        print("-" * 70)

        try:

            for chunk_number, chunk in enumerate(
                pd.read_csv(
                    file_path,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                )
            ):

                total_rows_read += len(chunk)

                # --------------------------------------------
                # Clean column names
                # --------------------------------------------

                chunk.columns = [
                    str(col).strip()
                    for col in chunk.columns
                ]

                # --------------------------------------------
                # Find Label column
                # --------------------------------------------

                label_column = None

                for col in chunk.columns:
                    if col.lower() == "label":
                        label_column = col
                        break

                if label_column is None:
                    print("WARNING: Label column not found.")
                    continue

                # --------------------------------------------
                # Clean labels
                # --------------------------------------------

                chunk[label_column] = chunk[label_column].apply(
                    clean_label
                )

                # --------------------------------------------
                # Replace infinity values
                # --------------------------------------------

                numeric_columns = chunk.select_dtypes(
                    include=[np.number]
                ).columns

                chunk[numeric_columns] = chunk[numeric_columns].replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                # --------------------------------------------
                # Remove rows with missing values
                # --------------------------------------------

                before = len(chunk)

                chunk = chunk.dropna()

                total_rows_cleaned += len(chunk)

                if len(chunk) == 0:
                    continue

                # --------------------------------------------
                # Process every traffic/attack class
                # --------------------------------------------

                for label, group in chunk.groupby(label_column):

                    # Maximum allowed rows for this class
                    if label.upper() == "BENIGN":
                        max_allowed = MAX_BENIGN
                    else:
                        max_allowed = MAX_PER_ATTACK

                    # Current number already collected
                    current_count = 0

                    if label in class_data:
                        current_count = len(class_data[label])

                    # Already enough samples?
                    if current_count >= max_allowed:
                        continue

                    remaining = max_allowed - current_count

                    # Select only required number
                    if len(group) > remaining:
                        group = group.sample(
                            n=remaining,
                            random_state=RANDOM_STATE
                        )

                    # Store
                    if label not in class_data:
                        class_data[label] = group.copy()
                    else:
                        class_data[label] = pd.concat(
                            [class_data[label], group],
                            ignore_index=True
                        )

                # --------------------------------------------
                # Progress
                # --------------------------------------------

                if chunk_number % 5 == 0:

                    current_total = sum(
                        len(df) for df in class_data.values()
                    )

                    print(
                        f"  Chunk {chunk_number + 1} | "
                        f"Rows read: {total_rows_read:,} | "
                        f"Selected: {current_total:,}"
                    )

        except Exception as e:

            print(f"\nERROR processing {filename}:")
            print(e)

    # ========================================================
    # Combine selected data
    # ========================================================

    print("\n" + "=" * 70)
    print("COMBINING SELECTED DATA")
    print("=" * 70)

    if not class_data:
        print("ERROR: No usable data was collected.")
        return

    print("\nClasses collected:")

    for label, df in class_data.items():
        print(f"{label}: {len(df):,}")

    data = pd.concat(
        class_data.values(),
        ignore_index=True
    )

    # --------------------------------------------------------
    # Shuffle dataset
    # --------------------------------------------------------

    data = data.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Final cleaning
    # --------------------------------------------------------

    label_column = None

    for col in data.columns:
        if col.lower() == "label":
            label_column = col
            break

    if label_column is not None:

        data[label_column] = data[label_column].apply(
            clean_label
        )

    # --------------------------------------------------------
    # Save processed dataset
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL DATASET")
    print("=" * 70)

    print(f"Rows: {len(data):,}")
    print(f"Columns: {len(data.columns)}")

    print("\nFinal class distribution:")

    if label_column:
        print(data[label_column].value_counts())

    print("\nSaving dataset...")

    data.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSUCCESS!")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nTotal rows originally read:")
    print(f"{total_rows_read:,}")

    print("\nRows after cleaning:")
    print(f"{total_rows_cleaned:,}")

    print("\nRows selected for training:")
    print(f"{len(data):,}")

    print("\nNext step:")
    print("Train the machine-learning model using this processed dataset.")


if __name__ == "__main__":
    main()