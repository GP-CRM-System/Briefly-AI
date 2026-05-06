import os
import json
import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="CRM Intelligence API")


# 1. LOAD PRE-TRAINED MODEL AT STARTUP

MODEL_DIR = "Models"
try:
    churn_artifact = joblib.load(os.path.join(MODEL_DIR, "Churn Model.joblib"))
    churn_model = churn_artifact["model"]
    train_cols = churn_artifact["columns"]
    best_threshold = float(churn_artifact["threshold"])
    median_days = churn_artifact.get("median_days")
    median_browsing = churn_artifact.get("median_browsing")
    
    # Load scaling config if it exists
    config_path = os.path.join(MODEL_DIR, 'churn_pipeline_config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            pipeline_config = json.load(f)
        scaled_features = pipeline_config.get("scaled_features", [])
    else:
        scaled_features = None
    print("Pre-trained Churn Model Loaded.", flush=True)
except Exception as e:
    print(f"Error loading model: {e}", flush=True)
    churn_model = None


# 2. EMBEDDED IBCF ENGINE

class IBCFEngine:
    def __init__(self, k=20, decay_lambda=0.005):
        self.k = k
        self.decay_lambda = decay_lambda
        self.interaction_weights = {"view": 1.0, "add_to_cart": 3.0, "purchase": 5.0}
        self._encoders = {}
        self.sim_matrix_ = None

    def _le(self, name):
        if name not in self._encoders:
            self._encoders[name] = LabelEncoder()
        return self._encoders[name]

    def fit(self, df):
        d = df.copy()
        d["u_idx"] = self._le("user").fit_transform(d["user_id"])
        d["i_idx"] = self._le("item").fit_transform(d["item_id"])
        d["int_w"] = d["interaction_type"].map(self.interaction_weights).fillna(1.0)
        
        d["timestamp"] = pd.to_datetime(d["timestamp"])
        max_ts = d["timestamp"].max()
        d["days_ago"] = (max_ts - d["timestamp"]).dt.total_seconds() / 86400.0
        d["time_w"] = np.exp(-self.decay_lambda * d["days_ago"])
        
        # --- RATING IMPUTATION LOGIC ---
        item_avg_ratings = d.groupby('item_id')['rating'].transform('mean')
        
        d['rating_imputed'] = d['rating'].fillna(item_avg_ratings).fillna(3.0)
        
        d["score"] = d["rating_imputed"] * d["int_w"] * d["time_w"]
        # -----------------------------------

        agg = d.groupby(["u_idx", "i_idx"])["score"].sum().reset_index()
        means = agg.groupby("u_idx")["score"].transform("mean")
        agg["score_c"] = agg["score"] - means
        
        n_users = d["u_idx"].nunique()
        n_items = d["i_idx"].nunique()
        mat = csr_matrix((agg["score_c"], (agg["u_idx"], agg["i_idx"])), shape=(n_users, n_items))
        
        S = cosine_similarity(mat.T.tocsr())
        S = (S - S.min()) / (S.max() - S.min() + 1e-9)
        np.fill_diagonal(S, 0.0)
        self.sim_matrix_ = np.clip(S, 0.0, 1.0)
        return self

    def get_similar_items(self, item_id, n=6):
        if item_id not in self._le("item").classes_:
            return []
        idx = self._le("item").transform([item_id])[0]
        sims = self.sim_matrix_[idx]
        top = np.argsort(sims)[::-1][:n]
        return [{"item_id": self._le("item").inverse_transform([i])[0], "similarity": float(sims[i])} for i in top]


# 3. API ENDPOINTS

@app.post("/process")
async def process_data(master_file: UploadFile = File(...), catalog_file: UploadFile = File(...)):
    if churn_model is None:
        return JSONResponse(content={"error": "Churn model not loaded on server."}, status_code=500)
    
    # 1. Read Uploaded Files
    df_master = pd.read_csv(master_file.file, parse_dates=['timestamp'])
    catalog_df = pd.read_csv(catalog_file.file)
    
    
    # A. CHURN PREDICTION
    
    churn_cols = ['customer_id', 'loyalty_member', 'days_since_last_purchase',
                  'browsing_frequency_per_week', 'satisfaction_score', 'engagement_score',
                  'total_purchases', 'avg_order_value', 'website_visits_last_month',
                  'email_open_rate', 'return_rate']
    
    avail_cols = [c for c in churn_cols if c in df_master.columns]
    df_churn = df_master[avail_cols].drop_duplicates(subset=['customer_id']).copy()
    
    if 'loyalty_member' in df_churn.columns:
        df_churn['loyalty_member'] = df_churn['loyalty_member'].map({'No': 0, 'Yes': 1, 0: 0, 1: 1})
        
    if 'days_since_last_purchase' in df_churn.columns:
        md = median_days if median_days is not None else df_churn['days_since_last_purchase'].median()
        df_churn['is_recently_active'] = (df_churn['days_since_last_purchase'] <= md).astype(int)
        df_churn['is_slipping_away'] = ((df_churn['days_since_last_purchase'] > md) &
                                        (df_churn['days_since_last_purchase'] <= md * 2)).astype(int)
        if 'browsing_frequency_per_week' in df_churn.columns and 'satisfaction_score' in df_churn.columns:
            mb = median_browsing if median_browsing is not None else df_churn['browsing_frequency_per_week'].median()
            df_churn['is_happy_lurker'] = ((df_churn['days_since_last_purchase'] > md) &
                                           (df_churn['browsing_frequency_per_week'] > mb) &
                                           (df_churn['satisfaction_score'] >= 8)).astype(int)
        df_churn = df_churn.drop('days_since_last_purchase', axis=1)

    if 'engagement_score' in df_churn.columns:
        df_churn = df_churn.drop('engagement_score', axis=1)

    customer_ids = df_churn['customer_id']
    X_churn = df_churn.drop(['customer_id'], axis=1, errors='ignore')

    # Scaling
    sf = scaled_features if scaled_features else [c for c in X_churn.columns if pd.api.types.is_numeric_dtype(X_churn[c]) and X_churn[c].nunique() > 10]
    for col in sf:
        if col in X_churn.columns:
            X_churn[f'{col}_percentile'] = X_churn[col].rank(pct=True)
            X_churn = X_churn.drop(columns=[col])

    # Align columns
    for col in train_cols:
        if col not in X_churn.columns:
            X_churn[col] = 0
    X_churn = X_churn[train_cols]

    churn_probs = churn_model.predict_proba(X_churn)[:, 1]
    churn_results = [{"Customer_ID": str(cid), "Churn_Probability": float(prob)} 
                     for cid, prob in zip(customer_ids, churn_probs)]

    
    # B. SEGMENTATION (On-the-fly)
    
    seg_cols = ['customer_id', 'age', 'gender', 'annual_income', 'spending_score',
                'total_purchases', 'avg_order_value', 'website_visits_last_month',
                'days_since_last_purchase', 'email_open_rate', 'subscription_tier',
                'region', 'preferred_category', 'return_rate', 'loyalty_points']
    avail_seg_cols = [c for c in seg_cols if c in df_master.columns]
    df_seg = df_master[avail_seg_cols].drop_duplicates(subset=['customer_id']).copy()

    X_seg = df_seg.drop('customer_id', axis=1)
    for col in X_seg.columns:
        if not pd.api.types.is_numeric_dtype(X_seg[col]):
            X_seg[col] = LabelEncoder().fit_transform(X_seg[col].astype(str))

    X_seg_scaled = StandardScaler().fit_transform(X_seg)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    segments = kmeans.fit_predict(X_seg_scaled)
    distances = kmeans.transform(X_seg_scaled)

    seg_results = []
    for i, cid in enumerate(df_seg['customer_id']):
        seg_results.append({
            "Customer_ID": str(cid),
            "Segment": int(segments[i]),
            "Distance_to_Segment_0": float(distances[i][0]),
            "Distance_to_Segment_1": float(distances[i][1]),
            "Distance_to_Segment_2": float(distances[i][2])
        })

    
    # C. IBCF RECOMMENDATIONS (On-the-fly)
    
    df_ibcf = df_master[['customer_id', 'item_id', 'rating', 'interaction_type', 'timestamp']].rename(
        columns={'customer_id': 'user_id'}
    ).copy()
    
    ibcf_engine = IBCFEngine(k=20).fit(df_ibcf)
    ibcf_results = {}
    
    for item_id in catalog_df['item_id'].tolist():
        sims = ibcf_engine.get_similar_items(item_id, n=10)
        if sims:
            ibcf_results[item_id] = sims

    
    # RETURN UNIFIED JSON PAYLOAD
    
    return JSONResponse(content={
        "training_threshold": best_threshold,
        "churn_results": churn_results,
        "segmentation_results": seg_results,
        "ibcf_recommendations": ibcf_results
    })

@app.get("/")
def health_check():
    return {"status": "CRM Intelligence API is running!"}