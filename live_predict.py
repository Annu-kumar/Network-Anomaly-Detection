import time
import os
import joblib
import pandas as pd

MODEL_PATH = "models/cicids2017_random_forest.pkl"
FEATURES_PATH = "models/feature_columns.pkl"
LIVE_CSV = "results/live/live_traffic.csv"


# ---------------------------------------------------------
# Load model
# ---------------------------------------------------------

model = joblib.load(MODEL_PATH)
model_features = joblib.load(FEATURES_PATH)


# ---------------------------------------------------------
# CICFlowMeter -> CIC-IDS2017 feature mapping
# ---------------------------------------------------------

FEATURE_MAP = {
    "Destination Port": "dst_port",
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Total Backward Packets": "tot_bwd_pkts",
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Total Length of Bwd Packets": "totlen_bwd_pkts",

    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Fwd Packet Length Std": "fwd_pkt_len_std",

    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean",
    "Bwd Packet Length Std": "bwd_pkt_len_std",

    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",

    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Std": "flow_iat_std",
    "Flow IAT Max": "flow_iat_max",
    "Flow IAT Min": "flow_iat_min",

    "Fwd IAT Total": "fwd_iat_tot",
    "Fwd IAT Mean": "fwd_iat_mean",
    "Fwd IAT Std": "fwd_iat_std",
    "Fwd IAT Max": "fwd_iat_max",
    "Fwd IAT Min": "fwd_iat_min",

    "Bwd IAT Total": "bwd_iat_tot",
    "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std",
    "Bwd IAT Max": "bwd_iat_max",
    "Bwd IAT Min": "bwd_iat_min",

    "Fwd PSH Flags": "fwd_psh_flags",
    "Bwd PSH Flags": "bwd_psh_flags",
    "Fwd URG Flags": "fwd_urg_flags",
    "Bwd URG Flags": "bwd_urg_flags",

    "Fwd Header Length": "fwd_header_len",
    "Bwd Header Length": "bwd_header_len",

    "Fwd Packets/s": "fwd_pkts_s",
    "Bwd Packets/s": "bwd_pkts_s",

    "Min Packet Length": "pkt_len_min",
    "Max Packet Length": "pkt_len_max",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Std": "pkt_len_std",
    "Packet Length Variance": "pkt_len_var",

    "FIN Flag Count": "fin_flag_cnt",
    "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "PSH Flag Count": "psh_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "CWE Flag Count": "cwr_flag_count",
    "ECE Flag Count": "ece_flag_cnt",

    "Down/Up Ratio": "down_up_ratio",

    "Average Packet Size": "pkt_size_avg",
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",

    "Fwd Header Length.1": "fwd_header_len",

    "Fwd Avg Bytes/Bulk": "fwd_byts_b_avg",
    "Fwd Avg Packets/Bulk": "fwd_pkts_b_avg",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg",

    "Bwd Avg Bytes/Bulk": "bwd_byts_b_avg",
    "Bwd Avg Packets/Bulk": "bwd_pkts_b_avg",
    "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",

    "Subflow Fwd Packets": "subflow_fwd_pkts",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Subflow Bwd Packets": "subflow_bwd_pkts",
    "Subflow Bwd Bytes": "subflow_bwd_byts",

    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "Init_Win_bytes_backward": "init_bwd_win_byts",

    "act_data_pkt_fwd": "fwd_act_data_pkts",
    "min_seg_size_forward": "fwd_seg_size_min",

    "Active Mean": "active_mean",
    "Active Std": "active_std",
    "Active Max": "active_max",
    "Active Min": "active_min",

    "Idle Mean": "idle_mean",
    "Idle Std": "idle_std",
    "Idle Max": "idle_max",
    "Idle Min": "idle_min",
}


print("=" * 70)
print("LIVE NETWORK ANOMALY DETECTION")
print("=" * 70)

print("Model features:", len(model_features))
print("Live CSV:", LIVE_CSV)
print("Waiting for live traffic...")
print()


# ---------------------------------------------------------
# Keep track of processed rows
# ---------------------------------------------------------

last_rows = 0


while True:

    try:

        if not os.path.exists(LIVE_CSV):
            time.sleep(2)
            continue

        # Check if file is temporarily empty
        if os.path.getsize(LIVE_CSV) == 0:
            time.sleep(1)
            continue

        try:
            df = pd.read_csv(LIVE_CSV)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            time.sleep(1)
            continue

        if df.empty:
            time.sleep(1)
            continue

        # -------------------------------------------------
        # Process only newly added rows
        # -------------------------------------------------

        if len(df) <= last_rows:
            time.sleep(2)
            continue

        new_data = df.iloc[last_rows:].copy()

        start_number = last_rows + 1

        last_rows = len(df)

        # -------------------------------------------------
        # Rename CICFlowMeter columns to model columns
        # -------------------------------------------------

        X = pd.DataFrame()

        missing_live_columns = []

        for model_feature in model_features:

            if model_feature not in FEATURE_MAP:

                missing_live_columns.append(model_feature)

            else:

                live_column = FEATURE_MAP[model_feature]

                if live_column not in new_data.columns:

                    missing_live_columns.append(
                        model_feature
                    )

                else:

                    X[model_feature] = new_data[live_column]

        # -------------------------------------------------
        # Check mapping
        # -------------------------------------------------

        if missing_live_columns:

            print("ERROR: Could not map these features:")
            print(missing_live_columns)
            break

        # -------------------------------------------------
        # Convert everything to numeric
        # -------------------------------------------------

        X = X.apply(pd.to_numeric, errors="coerce")

        X = X.replace(
            [float("inf"), float("-inf")],
            0
        )

        X = X.fillna(0)

        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------

        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

        print("-" * 70)

        for i, prediction in enumerate(predictions):

            confidence = probabilities[i].max() * 100

            flow_number = start_number + i

            print(f"Flow       : {flow_number}")
            print(f"Prediction : {prediction}")
            print(f"Confidence : {confidence:.2f}%")

            if str(prediction).upper() == "BENIGN":

                print("Status     : NORMAL")

            else:

                print("Status     : ⚠️ ATTACK / ANOMALY")

            print()

        time.sleep(2)


    except KeyboardInterrupt:

        print()
        print("Live detection stopped.")
        break


    except Exception as e:

        print("Error:", e)
        time.sleep(2)