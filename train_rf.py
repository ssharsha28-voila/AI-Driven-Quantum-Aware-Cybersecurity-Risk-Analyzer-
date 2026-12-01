import sys, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support, accuracy_score)

# ================= CONFIG =================
# Usage:  python train_rf.py [full | noport | behav]
MODE = sys.argv[1] if len(sys.argv) > 1 else "full"
TAG = MODE
CSV = "cleaned data/cic_ids2017_merged_normalized.csv"
CAP = 150_000      # max training rows per class (set None to use all rows: slower, larger model)

FEATS = ["Destination Port","Init_Win_bytes_backward","Bwd Header Length",
 "Avg Bwd Segment Size","Bwd Packets/s","Bwd Packet Length Mean","Flow Packets/s",
 "Fwd Packet Length Max","Total Length of Bwd Packets","Packet Length Mean",
 "min_seg_size_forward","Flow IAT Std","Fwd IAT Max","Flow Duration","Fwd IAT Total",
 "Subflow Bwd Bytes","Flow IAT Mean","Max Packet Length","Fwd Packet Length Mean",
 "Init_Win_bytes_forward"]

# environment-dependent features (depend on the network stack, not on attack behaviour)
ENV = ["Init_Win_bytes_backward","Init_Win_bytes_forward","Bwd Header Length","min_seg_size_forward"]

if MODE in ("noport", "behav"):
    FEATS = [f for f in FEATS if f != "Destination Port"]
if MODE == "behav":
    FEATS = [f for f in FEATS if f not in ENV]
print("mode:", MODE, "| features:", len(FEATS))
# ==========================================

CANON = {"benign":"BENIGN","bot":"Bot","ddos":"DDoS","ftp-patator":"FTP-Patator",
 "infiltration":"Infiltration","portscan":"PortScan","ssh-patator":"SSH-Patator",
 "heartbleed":"Heartbleed","dos hulk":"DoS Hulk","dos goldeneye":"DoS GoldenEye",
 "dos slowhttptest":"DoS Slowhttptest","dos slowloris":"DoS slowloris"}

def canon(x):
    s = " ".join(str(x).strip().lower().split())
    if s in CANON: return CANON[s]
    if s.startswith("web attack"):
        if "brute" in s: return "Web Attack - Brute Force"
        if "xss" in s:   return "Web Attack - XSS"
        if "sql" in s:   return "Web Attack - Sql Injection"
    return s

def to_category(label):
    s = str(label).strip().lower()
    if s == "benign": return "Benign"
    if "web attack" in s or "xss" in s or "sql" in s or "-web" in s: return "Web Attack"
    if "patator" in s or "ftp" in s or "ssh" in s or "brute" in s: return "Brute Force"
    if "portscan" in s or "port scan" in s: return "Port Scan"
    if "dos" in s: return "DoS/DDoS"
    return None                                    # bot, infiltration, heartbleed

def overall(y_true, y_pred):
    classes = sorted(set(y_true))
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ["macro", "weighted"]:
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=classes, average=avg, zero_division=0)
        out.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    return pd.DataFrame([out]).round(4)

# ---------- load and clean ----------
orig = {c.strip(): c for c in pd.read_csv(CSV, nrows=0).columns}
d = pd.read_csv(CSV, usecols=[orig[c] for c in FEATS + ["Label"]],
                dtype={orig[c]: "float32" for c in FEATS}, low_memory=False)
d.columns = d.columns.str.strip()
d["Label"] = d["Label"].map(canon)
assert d["Label"].nunique() == 15, d["Label"].unique()
d = d.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
print("rows after cleaning and deduplication:", len(d))
print(d["Label"].value_counts(), "\n")

# ---------- 80/20 stratified split ----------
Xtr, Xte, ytr, yte = train_test_split(d[FEATS], d["Label"], test_size=0.2,
                                      stratify=d["Label"], random_state=42)
print("train rows:", len(Xtr), " test rows:", len(Xte))

tr = pd.concat([Xtr, ytr], axis=1).sample(frac=1, random_state=42)
if CAP:
    tr = tr[tr.groupby("Label").cumcount() < CAP]
print("training rows used:", len(tr))

# ---------- train ----------
model = RandomForestClassifier(n_estimators=100, max_depth=30, min_samples_leaf=3,
                               class_weight="balanced_subsample", n_jobs=-1, random_state=42)
model.fit(tr[FEATS], tr["Label"])                  # DataFrame: feature names are stored in the model

# ---------- evaluate on the 20% test split ----------
pred = pd.Series(model.predict(Xte), index=yte.index)

print("\n=== 2017 test, per attack type ===")
print(classification_report(yte, pred, digits=4, zero_division=0))
pd.DataFrame(classification_report(yte, pred, output_dict=True, zero_division=0)).T \
  .to_csv(f"results_2017_{TAG}_classes.csv")

yc = yte.map(to_category)
pc = pred.map(to_category).fillna("Other")
m = yc.notna()
labels = sorted(set(yc[m]) | set(pc[m]))
print("=== 2017 test, project categories (comparable with 2018) ===")
print(classification_report(yc[m], pc[m], labels=labels, digits=4, zero_division=0))
print(labels)
print(confusion_matrix(yc[m], pc[m], labels=labels))
pd.DataFrame(classification_report(yc[m], pc[m], labels=labels, output_dict=True,
             zero_division=0)).T.to_csv(f"results_2017_{TAG}_categories.csv")

summary17 = overall(yc[m], pc[m])
print("\n=== 2017 overall ===\n", summary17.T)
summary17.to_csv(f"results_2017_{TAG}_overall.csv", index=False)

# ---------- save ----------
name = "rf_model_v2.pkl" if MODE == "full" else f"rf_model_v2_{MODE}.pkl"
joblib.dump(model, name, compress=3)
print("saved", name)