import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import json

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Product Categories and Names
categories = ['Electronics', 'Clothing', 'Books', 'Home & Kitchen', 'Sports', 'Toys']

products_by_category = {
    'Electronics': ['Smartphone', 'Laptop', 'Headphones', 'Smart Watch', 'Tablet', 'Camera', 'Speaker', 'Monitor'],
    'Clothing': ['T-Shirt', 'Jeans', 'Jacket', 'Shoes', 'Dress', 'Sweater', 'Shorts', 'Hat'],
    'Books': ['Fiction Novel', 'Self-Help Book', 'Cookbook', 'Biography', 'Textbook', 'Comic Book', 'Magazine'],
    'Home & Kitchen': ['Blender', 'Microwave', 'Coffee Maker', 'Vacuum Cleaner', 'Toaster', 'Knife Set'],
    'Sports': ['Football', 'Tennis Racket', 'Yoga Mat', 'Dumbbells', 'Bicycle', 'Running Shoes'],
    'Toys': ['Action Figure', 'Board Game', 'Puzzle', 'Doll', 'Building Blocks', 'Remote Car']
}

brands = ['Samsung', 'Apple', 'Sony', 'Nike', 'Adidas', 'Puma', 'Amazon Basics', 'Generic', 'Premium Brand']

# Generate Products
def generate_products(n=100):
    products = []
    for i in range(1, n+1):
        category = random.choice(categories)
        product_name = random.choice(products_by_category[category])
        brand = random.choice(brands)
        
        # Price based on category
        if category == 'Electronics':
            price = round(random.uniform(5000, 80000), 2)
        elif category == 'Clothing':
            price = round(random.uniform(500, 5000), 2)
        elif category == 'Books':
            price = round(random.uniform(200, 1500), 2)
        else:
            price = round(random.uniform(1000, 15000), 2)
        
        products.append({
            'product_id': f'P{i:04d}',
            'product_name': f'{brand} {product_name}',
            'category': category,
            'brand': brand,
            'price': price,
            'stock': random.randint(0, 500),
            'rating': round(random.uniform(3.0, 5.0), 1),
            'num_reviews': random.randint(10, 1000)
        })
    
    return pd.DataFrame(products)

# Generate Users
def generate_users(n=500):
    users = []
    for i in range(1, n+1):
        age = random.randint(18, 65)
        
        users.append({
            'user_id': f'U{i:04d}',
            'age': age,
            'gender': random.choice(['M', 'F', 'Other']),
            'city': random.choice(['Mumbai', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai', 'Kolkata', 'Pune']),
            'join_date': (datetime.now() - timedelta(days=random.randint(30, 1000))).strftime('%Y-%m-%d')
        })
    
    return pd.DataFrame(users)

# Generate Interactions (User-Product ratings/purchases)
def generate_interactions(users_df, products_df, n=2000):
    interactions = []
    
    for i in range(n):
        user_id = random.choice(users_df['user_id'].tolist())
        product_id = random.choice(products_df['product_id'].tolist())
        
        # Rating between 1-5
        rating = random.randint(1, 5)
        
        # Purchase or just view
        purchased = random.choice([True, False])
        
        # Timestamp
        timestamp = (datetime.now() - timedelta(days=random.randint(1, 365))).strftime('%Y-%m-%d %H:%M:%S')
        
        interactions.append({
            'user_id': user_id,
            'product_id': product_id,
            'rating': rating,
            'purchased': purchased,
            'timestamp': timestamp
        })
    
    return pd.DataFrame(interactions)

# Main execution
if __name__ == "__main__":
    print("🚀 Generating Synthetic E-Commerce Data...")
    
    # Generate datasets
    products_df = generate_products(100)
    users_df = generate_users(500)
    interactions_df = generate_interactions(users_df, products_df, 2000)
    
    # Save to CSV
    products_df.to_csv('data/products.csv', index=False)
    users_df.to_csv('data/users.csv', index=False)
    interactions_df.to_csv('data/interactions.csv', index=False)
    
    print(f"✅ Generated {len(products_df)} products")
    print(f"✅ Generated {len(users_df)} users")
    print(f"✅ Generated {len(interactions_df)} interactions")
    print("\n📁 Files saved:")
    print("   - data/products.csv")
    print("   - data/users.csv")
    print("   - data/interactions.csv")
    print("\n✨ Data generation complete!")