import os
import sys
import json
import pandas as pd
import requests
from flask import Flask, render_template_string, jsonify
from markupsafe import Markup

app = Flask(__name__)


# DYNAMIC DIRECTORY RESOLUTION

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


# CONFIGURATION

HF_API_URL = "https://mzidan1-brieflyai.hf.space/process"

# Securely load the Hugging Face token 
token_path = os.path.join(BASE_DIR, "HF Token.txt")
try:
    with open(token_path, "r", encoding="utf-8") as f:
        HF_API_TOKEN = f.readline().strip()
except FileNotFoundError:
    print(f"Error: 'HF Token.txt' not found at {token_path}!")
    HF_API_TOKEN = ""

SYNTHETIC_DIR = os.path.join(BASE_DIR, "Synthetic Data")
RESULTS_DIR = os.path.join(BASE_DIR, "Models Results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# LOAD LOCAL DATA & FETCH AI INFERENCE FROM HUGGING FACE

print("Initializing AI Command Center...")

master_path = os.path.join(SYNTHETIC_DIR, "master_synthetic_data.csv")
catalog_path = os.path.join(SYNTHETIC_DIR, "items_catalog.csv")

catalog_df = pd.read_csv(catalog_path)
items_meta = catalog_df.set_index("item_id").to_dict("index")
master_df = pd.read_csv(master_path, parse_dates=['timestamp'])

catalog_by_cat = {}
for _, row in catalog_df.iterrows():
    cat = row['item_category']
    if cat not in catalog_by_cat:
        catalog_by_cat[cat] = []
    catalog_by_cat[cat].append(row.to_dict())

customers = sorted(master_df['customer_id'].unique().tolist())
print(f"   Loaded: {len(customers)} customers, {len(catalog_df)} items, {len(master_df)} interactions")

print("Contacting Hugging Face AI Engine for Inference...")
try:
    if not HF_API_TOKEN:
        raise ValueError("Missing HF API Token")

    with open(master_path, 'rb') as f_master, open(catalog_path, 'rb') as f_cat:
        files = {
            'master_file': ('master_synthetic_data.csv', f_master, 'text/csv'),
            'catalog_file': ('items_catalog.csv', f_cat, 'text/csv')
        }
        headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
        
        response = requests.post(HF_API_URL, files=files, headers=headers)
        response.raise_for_status()
        
    ai_data = response.json()
    best_threshold = ai_data.get("training_threshold", 0.68)
    
    
    # SAVE AI INFERENCE DATA LOCALLY
    
    # 1. Churn
    churn_list = ai_data.get("churn_results", [])
    df_churn = pd.DataFrame(churn_list)
    if not df_churn.empty:
        stable = df_churn[df_churn['Churn_Probability'] < best_threshold]
        low_risk = df_churn[(df_churn['Churn_Probability'] >= best_threshold) & (df_churn['Churn_Probability'] < 0.80)]
        high_risk = df_churn[df_churn['Churn_Probability'] >= 0.80]
        
        stable.to_csv(os.path.join(RESULTS_DIR, "churn_stable.csv"), index=False)
        low_risk.to_csv(os.path.join(RESULTS_DIR, "churn_low_risk.csv"), index=False)
        high_risk.to_csv(os.path.join(RESULTS_DIR, "churn_high_risk.csv"), index=False)

    # 2. Segmentation
    seg_list = ai_data.get("segmentation_results", [])
    df_seg = pd.DataFrame(seg_list)
    if not df_seg.empty:
        df_seg.to_csv(os.path.join(RESULTS_DIR, "customer_segments.csv"), index=False)

    # 3. Recommendations
    ibcf_recs = ai_data.get("ibcf_recommendations", {})
    with open(os.path.join(RESULTS_DIR, "ibcf_recommendations.json"), "w", encoding="utf-8") as f:
        json.dump(ibcf_recs, f, indent=2)

    print("AI Inference complete and saved locally in 'Models Results/'!")
    
    # Map back to memory for UI
    churn_map = {row["Customer_ID"]: row["Churn_Probability"] for row in churn_list}
    seg_map = {row["Customer_ID"]: row for row in seg_list}

except Exception as e:
    print(f"Error communicating with Hugging Face API: {e}")
    if hasattr(e, 'response') and e.response is not None:
        print(f"   Server Response: {e.response.text}")
    print("Application aborted: AI inference data is required to run the Command Center.")
    sys.exit(1)  # Terminate the script immediately


# FLASK ROUTING

@app.route("/")
def index():
    template_path = os.path.join(BASE_DIR, "index.html")
    try:
        with open(template_path, "r", encoding="utf-8") as f:
            html_content = f.read()
    except FileNotFoundError:
        return f"Error: 'index.html' not found at {template_path}"

    return render_template_string(
        html_content,
        catalog_json=Markup(json.dumps(catalog_by_cat)),
        customers_json=Markup(json.dumps(customers)),
        training_threshold=Markup(json.dumps(float(best_threshold)))
    )

@app.route("/api/catalog")
def api_catalog():
    return jsonify(catalog_by_cat)

@app.route("/api/item/<item_id>/similar")
def api_similar(item_id):
    seed_meta = items_meta.get(item_id, {})
    similar = ibcf_recs.get(item_id, [])
    enriched = []
    for s in similar:
        meta = items_meta.get(s["item_id"], {})
        enriched.append({**s, **meta})
    return jsonify({"seed": {"item_id": item_id, **seed_meta}, "similar": enriched})

@app.route("/api/customers")
def api_customers():
    return jsonify(customers)

@app.route("/api/customer/<customer_id>")
def api_customer(customer_id):
    churn_prob = churn_map.get(customer_id, 0.0)
    seg_info = seg_map.get(customer_id, {
        "Segment": 0, "Distance_to_Segment_0": 0, "Distance_to_Segment_1": 0, "Distance_to_Segment_2": 0
    })
    
    cust_df = master_df[master_df['customer_id'] == customer_id].sort_values('timestamp', ascending=False)
    
    # --- NEW HISTORY LOOP ---
    history = []
    for _, row in cust_df.iterrows():
        # Handle NaN ratings safely for JSON serialization
        safe_rating = float(row["rating"]) if pd.notna(row["rating"]) else None
        
        history.append({
            "item_id": row["item_id"],
            "category": row["item_category"],
            "brand": row["brand"],
            "price": float(row["price"]),
            "type": row["interaction_type"],
            "rating": safe_rating,
            "device": row["device"],
            "time": row["timestamp"].strftime("%Y-%m-%d %H:%M") if pd.notna(row["timestamp"]) else ""
        })
    
    
    # --- NEW STATS CALCULATION ---
    # Calculate average rating only using actual non-null ratings
    valid_ratings = cust_df['rating'].dropna()
    safe_avg_rating = float(valid_ratings.mean()) if not valid_ratings.empty else 0.0
    
    stats = {
        "total": len(cust_df),
        "views": int((cust_df['interaction_type'] == 'view').sum()),
        "carts": int((cust_df['interaction_type'] == 'add_to_cart').sum()),
        "purchases": int((cust_df['interaction_type'] == 'purchase').sum()),
        "total_spent": float(cust_df[cust_df['interaction_type'] == 'purchase']['price'].sum()) if len(cust_df) > 0 else 0.0,
        "avg_rating": safe_avg_rating
    }
    
    return jsonify({
        "customer_id": customer_id,
        "churn_probability": float(churn_prob),
        "training_threshold": float(best_threshold),
        "segment": {
            "segment": int(seg_info.get("Segment", 0)),
            "dist_0": float(seg_info.get("Distance_to_Segment_0", 0)),
            "dist_1": float(seg_info.get("Distance_to_Segment_1", 0)),
            "dist_2": float(seg_info.get("Distance_to_Segment_2", 0))
        },
        "stats": stats,
        "history": history
    })

if __name__ == "__main__":
    app.run(debug=True, port=5010, use_reloader=False)