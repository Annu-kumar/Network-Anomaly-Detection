import os
import pandas as pd

DATASET_DIR = "dataset/CICIDS2017"


def main():
    print("=" * 70)
    print("CIC-IDS2017 DATASET INSPECTION")
    print("=" * 70)

    files = [
        f for f in os.listdir(DATASET_DIR)
        if f.lower().endswith(".csv")
    ]

    print(f"\nCSV files found: {len(files)}")

    if not files:
        print("No CSV files found!")
        return

    total_rows = 0

    for filename in files:
        path = os.path.join(DATASET_DIR, filename)

        print("\n" + "-" * 70)
        print("FILE:", filename)

        try:
            df = pd.read_csv(path, low_memory=False)

            print("Rows:", len(df))
            print("Columns:", len(df.columns))

            print("\nFirst 10 columns:")
            print(list(df.columns[:10]))

            print("\nLast 5 columns:")
            print(list(df.columns[-5:]))

            print("\nMissing values:", df.isnull().sum().sum())

            total_rows += len(df)

            # Find label column
            label_columns = [
                col for col in df.columns
                if str(col).strip().lower() == "label"
            ]

            if label_columns:
                label_col = label_columns[0]

                print("\nAttack/Traffic distribution:")
                print(df[label_col].value_counts())

        except Exception as e:
            print("ERROR:", e)

    print("\n" + "=" * 70)
    print("TOTAL ROWS:", total_rows)
    print("=" * 70)


if __name__ == "__main__":
    main()