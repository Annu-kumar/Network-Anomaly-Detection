import webbrowser
import threading
from flask import Flask, render_template, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

MODEL_PATH = "models/cicids2017_random_forest.pkl"
FEATURES_PATH = "models/feature_columns.pkl"
LIVE_CSV = "results/live/live_traffic.csv"

model = joblib.load(MODEL_PATH)
model_features = joblib.load(FEATURES_PATH)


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


def predict_traffic(df):

    X = pd.DataFrame()

    for feature in model_features:
        live_column = FEATURE_MAP[feature]
        X[feature] = df[live_column]

    X = X.apply(pd.to_numeric, errors="coerce")

    X = X.replace(
        [float("inf"), float("-inf")],
        0
    )

    X = X.fillna(0)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    return predictions, probabilities


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/live")
def live_data():

    if not os.path.exists(LIVE_CSV):
        return jsonify({
            "total": 0,
            "normal": 0,
            "attacks": 0,
            "anomaly_percentage": 0,
            "latest": None,
            "flows": []
        })

    try:
        df = pd.read_csv(LIVE_CSV)

    except Exception:
        return jsonify({
            "total": 0,
            "normal": 0,
            "attacks": 0,
            "anomaly_percentage": 0,
            "latest": None,
            "flows": []
        })

    if df.empty:
        return jsonify({
            "total": 0,
            "normal": 0,
            "attacks": 0,
            "anomaly_percentage": 0,
            "latest": None,
            "flows": []
        })

    predictions, probabilities = predict_traffic(df)

    df["prediction"] = predictions
    df["confidence"] = [
        round(p.max() * 100, 2)
        for p in probabilities
    ]

    df["status"] = df["prediction"].apply(
        lambda x: "NORMAL"
        if str(x).upper() == "BENIGN"
        else "ATTACK"
    )

    total = len(df)

    normal = int(
        (df["status"] == "NORMAL").sum()
    )

    attacks = total - normal

    anomaly_percentage = (
        (attacks / total) * 100
        if total > 0
        else 0
    )
    normal_percentage = (
    (normal / total) * 100
    if total > 0
    else 0
    )

    latest_row = df.iloc[-1]

    latest = {
        "prediction": str(latest_row["prediction"]),
        "confidence": float(latest_row["confidence"]),
        "status": str(latest_row["status"])
    }

    display_columns = [
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "protocol",
        "prediction",
        "confidence",
        "status"
    ]

    recent = df[display_columns].tail(20)

    flows = recent.to_dict(
        orient="records"
    )

    return jsonify({
    "total": total,
    "normal": normal,
    "attacks": attacks,

    "normal_percentage": round(
        normal_percentage,
        2
    ),

    "anomaly_percentage": round(
        anomaly_percentage,
        2
    ),
        "latest": latest,
        "flows": flows
    })


if __name__ == "__main__":

    print("=" * 60)
    print("NETSECURE AI - LIVE NETWORK ANOMALY DETECTION")
    print("=" * 60)
    print("Dashboard: http://127.0.0.1:5000")
    print()

    url = "http://127.0.0.1:5000"

    # Open browser automatically
    threading.Timer(
        1.5,
        lambda: webbrowser.open(url)
    ).start()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )