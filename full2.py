# app.py — Neighbor ML (predict attempts) with UI weights & capacity removals
# - Model: XGBoost Poisson (non-negative attempts)
# - Adds/removals files include predicted_attempts_speech
# - Capacity removals include mutual_pointing & predicted_attempts_speech (no lat/lon exported)

import os
import re
import json
import math
import time
import logging
import zipfile
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_file, redirect, flash, url_for
from werkzeug.utils import secure_filename

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor  # pip install xgboost

# =========================
# Defaults / Config
# =========================
TRAINING_MODE = "uploaded"        # or "external"
TRAINING_CSV  = r"C:\Users\Murad.HAssis\Desktop\KML 13_ may\CPICHpowerML\neighbors_training2.csv"

D_MAX_KM         = 4.0
AZ_TOL_DEG       = 60.0
BEAM_TOL_DEG     = 20.0

TOPK_PER_SRC_DEFAULT   = 5
MAX_NEIGHBORS_DEFAULT  = 31

LOW_ATTEMPTS_SPEECH = 2.0  # rule-based removal threshold

# default weights (overridable from the page)
W_DIST_DEFAULT = 0.7   # more weight → prefers nearer
W_ATT_DEFAULT  = 0.3   # more weight → prefers higher predicted attempts

# Auto-fix obvious dst lat/lon swaps internally (we don't export lat/lon)
AUTOFIX_DST_LATLON = True
AUTOFIX_SRC_LATLON = False

# =========================
# Flask
# =========================
app = Flask(__name__)
app.secret_key = 'supersecretkey'
app.config['TEMPLATES_AUTO_RELOAD'] = True

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
ALLOWED_EXTENSIONS = {'csv'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("neighbors-ml")

# =========================
# Utils
# =========================
def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def canon_cols(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: re.sub(r'[\s\-]+', '_', c.strip().lower()) for c in df.columns})

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    phi1 = np.radians(lat1); phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dl = np.radians(lon2 - lon1)
    a = np.sin(dphi/2.0)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dl/2.0)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def bearing_deg(a_lat, a_lon, b_lat, b_lon):
    phi1 = math.radians(a_lat); phi2 = math.radians(b_lat); dl = math.radians(b_lon - a_lon)
    y = math.sin(dl) * math.cos(phi2)
    x = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)

azdiff = angdiff

def carrier_suffix(cell_id: str) -> str:
    s = str(cell_id).strip()
    return s[-1] if s else ""

def _autofix_latlon_swaps(rel: pd.DataFrame) -> pd.DataFrame:
    rel = rel.copy()
    # fix target swaps if distance looks crazy
    if AUTOFIX_DST_LATLON and {"src_lat","src_lon","dst_lat","dst_lon"}.issubset(rel.columns):
        d_norm = haversine_km(rel["src_lat"].values, rel["src_lon"].values,
                              rel["dst_lat"].values, rel["dst_lon"].values)
        d_swap = haversine_km(rel["src_lat"].values, rel["src_lon"].values,
                              rel["dst_lon"].values, rel["dst_lat"].values)
        mask = (d_norm > 20.0) & (d_swap < 10.0) & (d_swap < 0.5 * d_norm)
        nfix = int(mask.sum())
        if nfix:
            rel.loc[mask, ["dst_lat","dst_lon"]] = rel.loc[mask, ["dst_lon","dst_lat"]].values
            logging.info(f"Auto-fixed {nfix} dst lat/lon swaps (heuristic).")

    # optional source swaps
    if AUTOFIX_SRC_LATLON and {"src_lat","src_lon","dst_lat","dst_lon"}.issubset(rel.columns):
        d_norm2 = haversine_km(rel["src_lat"].values, rel["src_lon"].values,
                               rel["dst_lat"].values, rel["dst_lon"].values)
        d_swap2 = haversine_km(rel["src_lon"].values, rel["src_lat"].values,
                               rel["dst_lat"].values, rel["dst_lon"].values)
        mask2 = (d_norm2 > 20.0) & (d_swap2 < 10.0) & (d_swap2 < 0.5 * d_norm2)
        nfix2 = int(mask2.sum())
        if nfix2:
            rel.loc[mask2, ["src_lat","src_lon"]] = rel.loc[mask2, ["src_lon","src_lat"]].values
            logging.info(f"Auto-fixed {nfix2} src lat/lon swaps (heuristic).")
    return rel

def detect_columns(df: pd.DataFrame) -> Dict[str, str]:
    c = df.columns
    def pick(start=None, contains=None):
        if start:
            for col in c:
                if col.startswith(start): return col
        if contains:
            for col in c:
                if all(k in col for k in contains): return col
        return None

    cols = {}
    cols["src_cell"] = pick(start="source_cell") or pick(contains=["source","cell"])
    cols["dst_cell"] = pick(contains=["target","neighbor"])
    cols["attempts_speech"] = pick(start="pmrladdattemptsbestcellspeech") or pick(contains=["attempt","speech"])
    cols["src_lon"]  = pick(start="source_cell_long") or pick(contains=["source","long"])
    cols["src_lat"]  = pick(start="source_cell_lat")  or pick(contains=["source","lat"])
    cols["src_az"]   = pick(start="source_cell_azimuth") or pick(contains=["source","azimuth"])
    cols["dst_lon"]  = pick(start="target_cell_long") or pick(contains=["target","long"])
    cols["dst_lat"]  = pick(start="target__cell_lat") or pick(start="target_cell_lat") or pick(contains=["target","lat"])
    cols["dst_az"]   = pick(start="target__cell_azimuth") or pick(start="target_cell_azimuth") or pick(contains=["target","azimuth"])

    required = ["src_cell","dst_cell","attempts_speech","src_lon","src_lat","src_az","dst_lon","dst_lat","dst_az"]
    missing = [k for k in required if cols.get(k) is None]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
    return cols

def load_relation_df(csv_path: str) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, encoding='utf-8', engine='python')
    df = canon_cols(raw)
    cols = detect_columns(df)
    rel = pd.DataFrame({
        "src_cell": df[cols["src_cell"]].astype(str).str.strip(),
        "dst_cell": df[cols["dst_cell"]].astype(str).str.strip(),
        "attempts_speech": pd.to_numeric(df[cols["attempts_speech"]], errors="coerce"),
        "src_lon":  pd.to_numeric(df[cols["src_lon"]], errors="coerce"),
        "src_lat":  pd.to_numeric(df[cols["src_lat"]], errors="coerce"),
        "src_az":   pd.to_numeric(df[cols["src_az"]], errors="coerce"),
        "dst_lon":  pd.to_numeric(df[cols["dst_lon"]], errors="coerce"),
        "dst_lat":  pd.to_numeric(df[cols["dst_lat"]], errors="coerce"),
        "dst_az":   pd.to_numeric(df[cols["dst_az"]], errors="coerce"),
    })
    rel["src_az"] = np.mod(rel["src_az"], 360.0)
    rel["dst_az"] = np.mod(rel["dst_az"], 360.0)
    rel = rel.dropna(subset=["src_lat","src_lon","dst_lat","dst_lon","src_az","dst_az","attempts_speech"]).copy()
    rel = _autofix_latlon_swaps(rel)

    # quick sanity log
    try:
        dcheck = haversine_km(rel["src_lat"].values, rel["src_lon"].values,
                              rel["dst_lat"].values, rel["dst_lon"].values)
        logging.info(f"[load_relation_df] distance km: p50={np.percentile(dcheck,50):.2f}, "
                     f"p90={np.percentile(dcheck,90):.2f}, max={np.max(dcheck):.2f}")
    except Exception:
        pass
    return rel

def engineer_features(rel: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    rel = rel.copy()
    rel["distance_km"] = haversine_km(rel["src_lat"], rel["src_lon"], rel["dst_lat"], rel["dst_lon"])
    rel["inv_distance"] = 1.0 / (1.0 + rel["distance_km"])

    br_src_to_dst = [bearing_deg(a,b,c,d) for a,b,c,d in zip(rel["src_lat"], rel["src_lon"], rel["dst_lat"], rel["dst_lon"])]
    br_dst_to_src = [bearing_deg(c,d,a,b) for a,b,c,d in zip(rel["src_lat"], rel["src_lon"], rel["dst_lat"], rel["dst_lon"])]

    rel["src_boresight_diff"] = [azdiff(sa, br) for sa, br in zip(rel["src_az"], br_src_to_dst)]
    rel["dst_boresight_diff"] = [azdiff(da, br) for da, br in zip(rel["dst_az"], br_dst_to_src)]
    rel["sector_az_align"] = [azdiff(sa, da) for sa, da in zip(rel["src_az"], rel["dst_az"])]

    rel["mutual_pointing"] = ((rel["src_boresight_diff"] <= BEAM_TOL_DEG) &
                              (rel["dst_boresight_diff"] <= BEAM_TOL_DEG)).astype(int)

    feature_cols = [
        "distance_km",
        "inv_distance",
        "src_boresight_diff",
        "dst_boresight_diff",
        "sector_az_align",
        "mutual_pointing",
    ]
    return rel, feature_cols

def train_xgb(rel_for_training: pd.DataFrame, feature_cols: list) -> Tuple[XGBRegressor, dict]:
    X = rel_for_training[feature_cols]
    y = rel_for_training["attempts_speech"].clip(lower=0)

    test_size = 0.25 if len(rel_for_training) >= 60 else (0.2 if len(rel_for_training) >= 20 else 0.0)
    if test_size > 0:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    else:
        X_train, y_train = X, y
        X_test, y_test = None, None

    model = XGBRegressor(
        objective="count:poisson",
        n_estimators=600,
        learning_rate=0.08,
        max_depth=6,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=1.0,
        max_delta_step=1,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    report = {}
    if X_test is not None:
        y_pred = np.clip(model.predict(X_test), 0, None)
        report["r2"] = float(r2_score(y_test, y_pred))
        report["mae"] = float(mean_absolute_error(y_test, y_pred))
    else:
        report["note"] = "Trained on all rows (no holdout)"

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    report["feature_importance"] = importances.to_dict()
    return model, report

def build_geo(rel_any: pd.DataFrame) -> pd.DataFrame:
    geo_src = rel_any[["src_cell","src_lat","src_lon","src_az"]].drop_duplicates().rename(
        columns={"src_cell":"cell_id","src_lat":"lat","src_lon":"lon","src_az":"az"})
    geo_dst = rel_any[["dst_cell","dst_lat","dst_lon","dst_az"]].drop_duplicates().rename(
        columns={"dst_cell":"cell_id","dst_lat":"lat","dst_lon":"lon","dst_az":"az"})
    geo = pd.concat([geo_src, geo_dst], ignore_index=True)
    geo = geo.drop_duplicates(subset=["cell_id"]).dropna(subset=["lat","lon","az"]).set_index("cell_id")
    return geo

def generate_same_carrier_candidates(geo: pd.DataFrame, existing_pairs: set,
                                     d_max_km: float, az_tol_deg: float) -> pd.DataFrame:
    rows = []
    cells = geo.index.tolist()
    for a in cells:
        a_geo = geo.loc[a]
        for b in cells:
            if a == b: continue
            if (a,b) in existing_pairs: continue
            if carrier_suffix(a) != carrier_suffix(b): continue  # same carrier only

            b_geo = geo.loc[b]
            d = haversine_km(a_geo.lat, a_geo.lon, b_geo.lat, b_geo.lon)
            if d > d_max_km: continue

            brg_src_to_dst = bearing_deg(a_geo.lat, a_geo.lon, b_geo.lat, b_geo.lon)
            brg_dst_to_src = bearing_deg(b_geo.lat, b_geo.lon, a_geo.lat, a_geo.lon)

            direct_pointing = azdiff(a_geo.az, brg_src_to_dst) <= az_tol_deg
            mutual_pointing = (azdiff(a_geo.az, brg_src_to_dst) <= BEAM_TOL_DEG) and \
                              (azdiff(b_geo.az, brg_dst_to_src) <= BEAM_TOL_DEG)
            if not (direct_pointing or mutual_pointing): continue

            rows.append({
                "src_cell": a, "dst_cell": b,
                "distance_km": float(d),
                "inv_distance": float(1/(1+d)),
                "src_boresight_diff": float(azdiff(a_geo.az, brg_src_to_dst)),
                "dst_boresight_diff": float(azdiff(b_geo.az, brg_dst_to_src)),
                "sector_az_align": float(azdiff(a_geo.az, b_geo.az)),
                "mutual_pointing": 1 if mutual_pointing else 0,
            })
    return pd.DataFrame(rows)

# Capacity removals builder (no lat/lon exported) — includes predicted_attempts_speech
def build_capacity_removals_without_coords(rel_infer: pd.DataFrame,
                                           proposed_adds: pd.DataFrame,
                                           max_neighbors: int) -> pd.DataFrame:
    """
    For each src_cell, if current + predicted_adds > max_neighbors,
    choose (overflow) lowest-attempt existing neighbors to remove.
    Includes predicted_attempts_speech and mutual_pointing; no lat/lon exported.
    """
    target_cols = [
        "src_cell","dst_cell","attempts_speech","predicted_attempts_speech",
        "distance_km","mutual_pointing",
        "current_neighbors","predicted_adds","overflow_needed","note"
    ]

    if rel_infer.empty or proposed_adds.empty:
        return pd.DataFrame(columns=target_cols)

    # ensure column exists
    if "predicted_attempts_speech" not in rel_infer.columns:
        rel_infer = rel_infer.copy()
        rel_infer["predicted_attempts_speech"] = 0.0

    curr_counts = rel_infer.groupby("src_cell")["dst_cell"].nunique()
    pred_counts = proposed_adds.groupby("src_cell")["dst_cell"].nunique()

    rows = []
    base_cols = [
        "src_cell","dst_cell","attempts_speech","predicted_attempts_speech",
        "distance_km","mutual_pointing"
    ]

    for src in sorted(set(curr_counts.index).union(set(pred_counts.index))):
        curr_n = int(curr_counts.get(src, 0))
        pred_n = int(pred_counts.get(src, 0))
        overflow = max(0, (curr_n + pred_n) - max_neighbors)
        if overflow <= 0:
            continue

        existing = rel_infer.loc[rel_infer["src_cell"] == src, base_cols].copy()
        if "mutual_pointing" not in existing.columns:
            existing["mutual_pointing"] = 0

        # lowest observed attempts first
        existing = existing.sort_values("attempts_speech", ascending=True)
        to_remove = existing.head(overflow).copy()

        for _, r in to_remove.iterrows():
            rows.append({
                "src_cell": r["src_cell"],
                "dst_cell": r["dst_cell"],
                "attempts_speech": float(r.get("attempts_speech", 0.0)),
                "predicted_attempts_speech": float(r.get("predicted_attempts_speech", 0.0)),
                "distance_km": float(r.get("distance_km", 0.0)),
                "mutual_pointing": int(r.get("mutual_pointing", 0)),
                "current_neighbors": curr_n,
                "predicted_adds": pred_n,
                "overflow_needed": overflow,
                "note": "remove_lowest_attempts_to_fit_capacity"
            })

    cap_df = pd.DataFrame(rows)
    for col in target_cols:
        if col not in cap_df.columns:
            cap_df[col] = [] if col in ("src_cell","dst_cell","note") else np.nan
    cap_df = cap_df[target_cols]
    logging.info(f"[capacity_removals] columns exported: {list(cap_df.columns)}  rows={len(cap_df)}")
    return cap_df

# =========================
# Train + Inference + Outputs
# =========================
def train_and_generate_outputs(uploaded_csv: str,
                               training_csv: Optional[str],
                               d_max_km: float,
                               az_tol_deg: float,
                               topk_per_src: int,
                               max_neighbors: int,
                               low_attempts_speech: float,
                               w_dist: float,
                               w_att: float) -> Tuple[str, str, str, str]:
    # ---- Train ----
    rel_train = load_relation_df(training_csv if training_csv else uploaded_csv)
    rel_train, feature_cols = engineer_features(rel_train)
    model, report = train_xgb(rel_train, feature_cols)

    # ---- Report ----
    model_report_path = os.path.join(OUTPUT_FOLDER, "model_report.txt")
    with open(model_report_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2))

    # ---- Inference base ----
    rel_infer = load_relation_df(uploaded_csv)
    rel_infer, feature_cols = engineer_features(rel_infer)  # keep feature_cols from here!

    # Predict attempts for existing relations — used in removal CSVs
    rel_infer["predicted_attempts_speech"] = np.clip(
        model.predict(rel_infer[feature_cols]), 0, None
    )

    geo = build_geo(rel_infer)
    existing = set(zip(rel_infer["src_cell"], rel_infer["dst_cell"]))

    # ---- Candidates ----
    cand = generate_same_carrier_candidates(geo, existing, d_max_km, az_tol_deg)

    # ---- Score + TopK (adds) ----
    proposed_adds = pd.DataFrame()
    if len(cand):
        # ensure features
        for col in feature_cols:
            if col not in cand.columns:
                if col == "inv_distance" and "distance_km" in cand.columns:
                    cand["inv_distance"] = 1.0 / (1.0 + cand["distance_km"])
                else:
                    cand[col] = 0.0

        cand_feats = cand[feature_cols]
        cand["predicted_attempts_speech"] = np.clip(model.predict(cand_feats), 0, None)

        # dataset-wide min–max
        d_min, d_max = cand["distance_km"].min(), cand["distance_km"].max()
        cand["norm_dist"] = 1.0 - (cand["distance_km"] - d_min) / (d_max - d_min) if d_max > d_min else 1.0

        a_min, a_max = cand["predicted_attempts_speech"].min(), cand["predicted_attempts_speech"].max()
        cand["norm_att"] = (cand["predicted_attempts_speech"] - a_min) / (a_max - a_min) if a_max > a_min else 1.0

        cand["combo_score"] = w_dist * cand["norm_dist"] + w_att * cand["norm_att"]

        proposed_adds = (
            cand.sort_values(["src_cell", "combo_score"], ascending=[True, False])
                .groupby("src_cell").head(topk_per_src)
                .reset_index(drop=True)
        )

    adds_path = os.path.join(OUTPUT_FOLDER, "proposed_adds_ml_samecarrier.csv")
    logging.info(f"[write] adds -> {adds_path}  cols={list(proposed_adds.columns) if len(proposed_adds) else 'EMPTY'}")
    (proposed_adds if len(proposed_adds) else pd.DataFrame(columns=[
        "src_cell","dst_cell","distance_km","inv_distance",
        "src_boresight_diff","dst_boresight_diff","sector_az_align",
        "mutual_pointing","predicted_attempts_speech","norm_dist","norm_att","combo_score"
    ])).to_csv(adds_path, index=False)

    # ---- Rule-based removals (very low attempts) + include predicted_attempts_speech ----
    removals = (rel_infer.loc[(rel_infer["attempts_speech"] <= low_attempts_speech),
                              ["src_cell","dst_cell","attempts_speech","predicted_attempts_speech",
                               "distance_km","src_boresight_diff","dst_boresight_diff","sector_az_align"]]
                          .sort_values(["attempts_speech"], ascending=[True]).reset_index(drop=True))
    removals_path = os.path.join(OUTPUT_FOLDER, "proposed_removals_ml.csv")
    logging.info(f"[write] removals -> {removals_path}  cols={list(removals.columns) if len(removals) else 'EMPTY'}")
    (removals if len(removals) else pd.DataFrame(columns=[
        "src_cell","dst_cell","attempts_speech","predicted_attempts_speech",
        "distance_km","src_boresight_diff","dst_boresight_diff","sector_az_align"
    ])).to_csv(removals_path, index=False)

    # ---- Capacity removals (fit ≤ max_neighbors), include predicted & mutual_pointing; no lat/lon exported ----
    capacity_removals = build_capacity_removals_without_coords(rel_infer=rel_infer,
                                                               proposed_adds=proposed_adds,
                                                               max_neighbors=max_neighbors)
    capacity_path = os.path.join(OUTPUT_FOLDER, "proposed_capacity_removals.csv")
    logging.info(f"[write] capacity_removals -> {capacity_path}  cols={list(capacity_removals.columns) if len(capacity_removals) else 'EMPTY'}")
    (capacity_removals if len(capacity_removals) else pd.DataFrame(columns=[
        "src_cell","dst_cell","attempts_speech","predicted_attempts_speech",
        "distance_km","mutual_pointing",
        "current_neighbors","predicted_adds","overflow_needed","note"
    ])).to_csv(capacity_path, index=False)

    return model_report_path, adds_path, removals_path, capacity_path

# =========================
# Routes
# =========================
@app.route('/')
def home():
    return render_template('index7.html',
                           default_topk=TOPK_PER_SRC_DEFAULT,
                           default_max_neighbors=MAX_NEIGHBORS_DEFAULT,
                           default_w_dist=W_DIST_DEFAULT,
                           default_w_att=W_ATT_DEFAULT,
                           default_az_tol_deg=AZ_TOL_DEG)  # show current backend default

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'upload_file' not in request.files:
        flash('No file part'); return redirect(url_for('home'))
    file = request.files['upload_file']
    if file.filename == '':
        flash('No selected file'); return redirect(url_for('home'))
    if not allowed_file(file.filename):
        flash('Invalid file type. Please upload a CSV.'); return redirect(url_for('home'))

    # helpers for parsing + clamping
    def _get_int(name, default, lo, hi):
        try: val = int(request.form.get(name, default))
        except Exception: val = default
        return max(lo, min(hi, val))

    def _get_float(name, default, lo, hi):
        try: val = float(request.form.get(name, default))
        except Exception: val = default
        return max(lo, min(hi, val))

    topk_per_src = _get_int('topk_per_src', TOPK_PER_SRC_DEFAULT, 1, 20)
    max_neighbors = _get_int('max_neighbors', MAX_NEIGHBORS_DEFAULT, 5, 64)

    w_dist = _get_float('w_dist', W_DIST_DEFAULT, 0.0, 1.0)
    w_att  = _get_float('w_att',  W_ATT_DEFAULT,  0.0, 1.0)
    # normalize weights (fallback if both ~0)
    if (w_dist + w_att) <= 1e-6:
        w_dist, w_att = W_DIST_DEFAULT, W_ATT_DEFAULT
    else:
        s = w_dist + w_att
        w_dist /= s; w_att /= s

    fname = secure_filename(file.filename)
    fpath = os.path.join(UPLOAD_FOLDER, fname)
    file.save(fpath)

    try:
        training_csv = None
        if TRAINING_MODE.lower() == "external":
            training_csv = TRAINING_CSV
            if not os.path.exists(training_csv):
                flash(f"Training CSV not found: {training_csv}")
                return redirect(url_for('home'))
        form_az = request.form.get('az_tol_deg', type=float)
        az_tol = float(form_az) if (form_az is not None and not math.isnan(form_az)) else AZ_TOL_DEG

        model_report_path, adds_path, removals_path, capacity_path = train_and_generate_outputs(
            uploaded_csv=fpath,
            training_csv=training_csv,
            d_max_km=D_MAX_KM,
            az_tol_deg=az_tol,
            topk_per_src=topk_per_src,
            max_neighbors=max_neighbors,
            low_attempts_speech=LOW_ATTEMPTS_SPEECH,
            w_dist=w_dist,
            w_att=w_att
        )

        ts = time.strftime('%Y%m%d_%H%M%S')
        zip_name = f'neighbor_ml_samecarrier_{ts}.zip'
        zip_path = os.path.join(OUTPUT_FOLDER, zip_name)
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.write(model_report_path, arcname='model_report.txt')
            zf.write(adds_path, arcname='proposed_adds_ml_samecarrier.csv')
            zf.write(removals_path, arcname='proposed_removals_ml.csv')
            zf.write(capacity_path, arcname='proposed_capacity_removals.csv')

        return send_file(zip_path, as_attachment=True)

    except Exception as e:
        logger.exception("Neighbor ML failed")
        flash(f"Error: {e}")
        return redirect(url_for('home'))

@app.route('/analyze2', methods=['POST'])
def analyze2():
    flash('RET Optimization not configured in this build.')
    return redirect(url_for('home'))
# ---------------------------
# Map viewer: upload base CSV + capacity_removals.csv and visualize relations
# ---------------------------
from flask import jsonify
import json

@app.route('/visualize', methods=['GET'])
def visualize_page():
    # Simple upload page (map loads after POST)
    return render_template('map_upload.html')

@app.route('/visualize', methods=['POST'])
def visualize_post():
    if 'base_csv' not in request.files or 'capacity_csv' not in request.files:
        flash('Please upload base CSV and proposed_capacity_removals.csv (adds CSV optional).')
        return redirect(url_for('visualize_page'))

    base_f = request.files['base_csv']
    cap_f  = request.files['capacity_csv']
    adds_f = request.files.get('adds_csv')

    if base_f.filename == '' or cap_f.filename == '':
        flash('Please choose files to upload.')
        return redirect(url_for('visualize_page'))

    if not (allowed_file(base_f.filename) and allowed_file(cap_f.filename) and (adds_f.filename == '' or allowed_file(adds_f.filename))):
        flash('Files must be CSV.')
        return redirect(url_for('visualize_page'))

    base_path = os.path.join(UPLOAD_FOLDER, secure_filename(base_f.filename))
    cap_path  = os.path.join(UPLOAD_FOLDER, secure_filename(cap_f.filename))
    base_f.save(base_path); cap_f.save(cap_path)

    adds_path = None
    if adds_f and adds_f.filename:
        adds_path = os.path.join(UPLOAD_FOLDER, secure_filename(adds_f.filename))
        adds_f.save(adds_path)

    # Build per-cell geometry from base CSV
    base_rel = load_relation_df(base_path)
    base_rel, _ = engineer_features(base_rel)
    cell_geo = {}
    for _, r in base_rel.iterrows():
        cell_geo.setdefault(r['src_cell'], {'lat': float(r['src_lat']), 'lon': float(r['src_lon']), 'az': float(r['src_az'])})
        cell_geo.setdefault(r['dst_cell'], {'lat': float(r['dst_lat']), 'lon': float(r['dst_lon']), 'az': float(r['dst_az'])})

    # Load capacity removals
    cap_df = pd.read_csv(cap_path)
    cap_needed = ["src_cell","dst_cell","attempts_speech","predicted_attempts_speech",
                  "distance_km","mutual_pointing","current_neighbors","predicted_adds","overflow_needed","note"]
    miss_cap = [c for c in cap_needed if c not in cap_df.columns]
    if miss_cap:
        flash(f"Capacity file missing columns: {miss_cap}")
        return redirect(url_for('visualize_page'))

    cap_rels = []
    for _, r in cap_df.iterrows():
        s = str(r["src_cell"]); d = str(r["dst_cell"])
        if s in cell_geo and d in cell_geo:
            cap_rels.append({
                "src_cell": s, "dst_cell": d,
                "src_lat": cell_geo[s]["lat"], "src_lon": cell_geo[s]["lon"], "src_az": cell_geo[s]["az"],
                "dst_lat": cell_geo[d]["lat"], "dst_lon": cell_geo[d]["lon"], "dst_az": cell_geo[d]["az"],
                "attempts_speech": float(r.get("attempts_speech", 0.0)),
                "predicted_attempts_speech": float(r.get("predicted_attempts_speech", 0.0)),
                "distance_km": float(r.get("distance_km", 0.0)),
                "mutual_pointing": int(r.get("mutual_pointing", 0)),
                "current_neighbors": int(r.get("current_neighbors", 0)),
                "predicted_adds": int(r.get("predicted_adds", 0)),
                "overflow_needed": int(r.get("overflow_needed", 0)),
                "note": str(r.get("note",""))
            })

    # Load adds CSV (optional)
    adds_rels = []
    if adds_path:
        adds_df = pd.read_csv(adds_path)
        # minimal columns we expect; flexible names are ok
        needed_adds = ["src_cell","dst_cell","distance_km","predicted_attempts_speech"]
        miss_adds = [c for c in needed_adds if c not in adds_df.columns]
        if miss_adds:
            flash(f"Adds file missing columns: {miss_adds}. Will still open map without adds.")
        else:
            for _, r in adds_df.iterrows():
                s = str(r["src_cell"]); d = str(r["dst_cell"])
                if s in cell_geo and d in cell_geo:
                    adds_rels.append({
                        "src_cell": s, "dst_cell": d,
                        "src_lat": cell_geo[s]["lat"], "src_lon": cell_geo[s]["lon"], "src_az": cell_geo[s]["az"],
                        "dst_lat": cell_geo[d]["lat"], "dst_lon": cell_geo[d]["lon"], "dst_az": cell_geo[d]["az"],
                        "distance_km": float(r.get("distance_km", 0.0)),
                        "predicted_attempts_speech": float(r.get("predicted_attempts_speech", 0.0)),
                        "mutual_pointing": int(r.get("mutual_pointing", 0)),
                        # carry combo_score if present (nice to see)
                        "combo_score": float(r.get("combo_score", np.nan))
                    })

    if not cap_rels and not adds_rels:
        flash("No mappable rows found. Check that CSVs match the same network snapshot and include lat/lon.")
        return redirect(url_for('visualize_page'))

    return render_template('map_view.html',
                           cap_relations_json=json.dumps(cap_rels),
                           adds_relations_json=json.dumps(adds_rels))


if __name__ == '__main__':
    # Local only: app.run(host='127.0.0.1', port=5000, debug=True)
    app.run(host='10.200.34.160', port=5000, debug=True)
