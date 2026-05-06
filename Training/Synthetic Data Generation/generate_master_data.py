import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def main():
    os.makedirs("Synthetic Data", exist_ok=True)
    os.makedirs("Datasets", exist_ok=True)
    
    rng = np.random.RandomState(42)
    
    # Load from the new unified items catalog
    items_meta = pd.read_csv("Synthetic Data/items_catalog.csv")
    cat_to_items = items_meta.groupby("item_category")["item_id"].apply(list).to_dict()
    
    n_customers = 1000
    n_interactions = 15000
    
    
    # GENERATE CUSTOMER BASE (Churn + Segmentation features)
    
    customers = []
    for i in range(n_customers):
        persona = rng.choice([0, 1, 2], p=[0.3, 0.4, 0.3])
        
        if persona == 0:  # Premium Loyalist
            age = rng.randint(35, 65)
            gender = rng.choice([0, 1])
            income = rng.lognormal(11.5, 0.3)
            spend = rng.uniform(75, 100)
            purchases = rng.randint(15, 50)
            aov = income / purchases * rng.uniform(0.1, 0.3)
            visits = rng.randint(5, 15)
            days_since = rng.randint(1, 30)
            email_rate = rng.uniform(0.6, 0.9)
            tier = 2
            region = rng.choice([0, 1, 2])
            pref_cat = rng.choice(["Electronics", "Home"])
            returns = rng.uniform(0.0, 0.1)
            points = purchases * 50
            loyalty_member = 1
            browsing = rng.uniform(8, 20)
            satisfaction = rng.uniform(7, 10)
            engagement = rng.uniform(70, 100)
            
        elif persona == 1:  # Window Shopper
            age = rng.randint(18, 30)
            gender = rng.choice([0, 1])
            income = rng.lognormal(10.0, 0.4)
            spend = rng.uniform(10, 40)
            purchases = rng.randint(1, 5)
            aov = rng.uniform(10, 40)
            visits = rng.randint(20, 50)
            days_since = rng.randint(10, 90)
            email_rate = rng.uniform(0.1, 0.4)
            tier = 0
            region = rng.choice([0, 1, 2])
            pref_cat = rng.choice(["Books", "Clothing"])
            returns = rng.uniform(0.1, 0.3)
            points = purchases * 10
            loyalty_member = 0
            browsing = rng.uniform(15, 40)
            satisfaction = rng.uniform(3, 6)
            engagement = rng.uniform(20, 50)
            
        else:  # Casual / Bargain Hunter
            age = rng.randint(25, 55)
            gender = rng.choice([0, 1])
            income = rng.lognormal(10.5, 0.3)
            spend = rng.uniform(30, 70)
            purchases = rng.randint(5, 15)
            aov = rng.uniform(20, 60)
            visits = rng.randint(10, 25)
            days_since = rng.randint(30, 180)
            email_rate = rng.uniform(0.2, 0.5)
            tier = 1
            region = rng.choice([0, 1, 2])
            pref_cat = rng.choice(["Electronics", "Books", "Clothing", "Home"])
            returns = rng.uniform(0.2, 0.5)
            points = purchases * 25
            loyalty_member = rng.choice([0, 1], p=[0.7, 0.3])
            browsing = rng.uniform(5, 15)
            satisfaction = rng.uniform(4, 7)
            engagement = rng.uniform(30, 60)
        
        # Churn target logic (For Training Dataset ONLY)
        churn_score = (
            (days_since > 60) * 0.3 +
            (satisfaction < 5) * 0.3 +
            (engagement < 30) * 0.2 +
            (email_rate < 0.2) * 0.1 +
            (purchases < 3) * 0.1 +
            rng.random() * 0.2
        )
        churned = 1 if churn_score > 0.5 else 0
        
        age_group = "18-24" if age < 25 else "25-34" if age < 35 else "35-44" if age < 45 else "45-54" if age < 55 else "55+"
        location = rng.choice(["New York", "London", "Tokyo", "Berlin", "Sydney", "Mumbai", "São Paulo"])
        
        customers.append({
            'customer_id': f"cust_{i:04d}",
            'age': age,
            'gender': gender,
            'annual_income': round(income, 2),
            'spending_score': round(spend, 2),
            'total_purchases': purchases,
            'avg_order_value': round(aov, 2),
            'website_visits_last_month': visits,
            'days_since_last_purchase': days_since,
            'email_open_rate': round(email_rate, 2),
            'subscription_tier': tier,
            'region': region,
            'preferred_category': pref_cat,
            'return_rate': round(returns, 2),
            'loyalty_points': points,
            'loyalty_member': 'Yes' if loyalty_member else 'No',
            'churned': 'Yes' if churned else 'No', 
            'browsing_frequency_per_week': round(browsing, 2),
            'satisfaction_score': round(satisfaction, 2),
            'engagement_score': round(engagement, 2),
            'age_group': age_group,
            'location': location
        })
    
    df_customers = pd.DataFrame(customers)
    
    
    # GENERATE INTERACTIONS (Master Inference Data)
    
    devices = ["mobile", "desktop", "tablet"]
    times = ["morning", "afternoon", "evening", "night"]
    base_ts = datetime(2024, 1, 1)
    
    interactions = []
    for _ in range(n_interactions):
        cust = rng.choice(customers)
        uid = cust['customer_id']
        
        if rng.random() < 0.7:
            cat = cust['preferred_category']
        else:
            cat = rng.choice(items_meta['item_category'].unique())
        
        cat_items = cat_to_items.get(cat, items_meta['item_id'].tolist())
        iid = rng.choice(cat_items)
        item_row = items_meta[items_meta['item_id'] == iid].iloc[0]
        
        # --- NULL-SUPPORTING RATING LOGIC ---
        r = rng.random()
        rating = np.nan
        
        if r < 0.55:
            itype = "view"
        elif r < 0.82:
            itype = "add_to_cart"
        else:
            itype = "purchase"
            # Only ~25% of purchases leave an explicit rating
            if rng.random() < 0.25:
                rating = round(rng.uniform(3.5, 5.0), 1)
        # ----------------------------------------
        
        row = {
            'customer_id': uid,
            'item_id': iid,
            'item_category': item_row['item_category'],
            'price': item_row['price'],
            'brand': item_row['brand'],
            'tags': item_row['tags'],
            'rating': rating,
            'interaction_type': itype,
            'timestamp': base_ts + timedelta(days=rng.randint(0, 180), hours=rng.randint(0, 24), minutes=rng.randint(0, 60)),
            'device': rng.choice(devices, p=[0.5, 0.35, 0.15]),
            'session_id': f"session_{rng.randint(1, n_interactions // 5)}",
            'time_of_day': rng.choice(times),
        }
        # Merge all customer-level columns EXCEPT 'churned' to prevent data leakage in inference data
        for k, v in cust.items():
            if k not in ['customer_id', 'churned']:
                row[k] = v
        interactions.append(row)
    
    df_master = pd.DataFrame(interactions)
    df_master.to_csv("Synthetic Data/master_synthetic_data.csv", index=False)
    
    
    # DERIVE CHURN DATASET FOR ONE-TIME TRAINING
    
    churn_cols = ['customer_id', 'loyalty_member', 'churned', 'days_since_last_purchase',
                  'browsing_frequency_per_week', 'satisfaction_score', 'engagement_score',
                  'total_purchases', 'avg_order_value', 'website_visits_last_month',
                  'email_open_rate', 'return_rate']
    df_churn = df_customers[churn_cols].copy()
    df_churn = df_churn.rename(columns={'customer_id': 'Customer_ID'})
    df_churn.to_csv("Datasets/Churn Dataset.csv", index=False)
    
    print(f"Master synthetic inference data: {len(df_master)} interactions (No target labels leaked)")
    print(f"Isolated Churn training dataset: {len(df_churn)} customers")
    print(f"All files saved to 'Synthetic Data/' and 'Datasets/'")

if __name__ == "__main__":
    main()