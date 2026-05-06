import os
import pandas as pd
import numpy as np

def main():
    os.makedirs("Synthetic Data", exist_ok=True)
    
    categories = ["Electronics", "Books", "Clothing", "Home", "Sports", "Food"]
    brands = [f"brand_{i:02d}" for i in range(1, 21)]
    all_tags = ["popular", "new", "sale", "premium", "eco-friendly", "trending", 
                "bestseller", "limited", "organic", "handmade"]
    
    n_items = 600
    rng = np.random.RandomState(42)
    
    items = []
    for i in range(n_items):
        items.append({
            "item_id": f"item_{i:04d}",
            "item_category": rng.choice(categories),
            "brand": rng.choice(brands),
            "price": round(rng.lognormal(3.0, 1.0), 2),
            "tags": ", ".join(rng.choice(all_tags, size=rng.randint(2, 5), replace=False))
        })
    
    df = pd.DataFrame(items)
    
    # Export single file with ALL item data (catalog + metadata combined)
    df.to_csv("Synthetic Data/items_catalog.csv", index=False)
    
    print(f"Generated {n_items} items in 'Synthetic Data/items_catalog.csv'")

if __name__ == "__main__":
    main()