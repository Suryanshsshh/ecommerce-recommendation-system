import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import pickle
import os

print("🤖 Starting ML Model Training...")

# Load data
print("📊 Loading datasets...")
products_df = pd.read_csv('data/products.csv')
users_df = pd.read_csv('data/users.csv')
interactions_df = pd.read_csv('data/interactions.csv')

print(f"✅ Loaded {len(products_df)} products")
print(f"✅ Loaded {len(users_df)} users")
print(f"✅ Loaded {len(interactions_df)} interactions")

# ==========================================
# 1. COLLABORATIVE FILTERING MODEL
# ==========================================
print("\n🔧 Building Collaborative Filtering Model...")

# Create user-product rating matrix
rating_matrix = interactions_df.pivot_table(
    index='user_id',
    columns='product_id',
    values='rating',
    fill_value=0
)

# Calculate user similarity using cosine similarity
user_similarity = cosine_similarity(rating_matrix)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=rating_matrix.index,
    columns=rating_matrix.index
)

print("✅ User similarity matrix created")

# ==========================================
# 2. CONTENT-BASED FILTERING MODEL
# ==========================================
print("\n🔧 Building Content-Based Filtering Model...")

# Create product features matrix
# One-hot encode category and brand
products_features = pd.get_dummies(products_df[['category', 'brand']])

# Add normalized price and rating
scaler = MinMaxScaler()
products_features['price_normalized'] = scaler.fit_transform(products_df[['price']])
products_features['rating_normalized'] = scaler.fit_transform(products_df[['rating']])

# Calculate product similarity
product_similarity = cosine_similarity(products_features)
product_similarity_df = pd.DataFrame(
    product_similarity,
    index=products_df['product_id'],
    columns=products_df['product_id']
)

print("✅ Product similarity matrix created")

# ==========================================
# 3. HYBRID RECOMMENDATION FUNCTIONS
# ==========================================

def get_collaborative_recommendations(user_id, top_n=5):
    """Get recommendations based on similar users"""
    
    if user_id not in rating_matrix.index:
        return []
    
    # Find similar users
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:11]
    
    # Get products rated highly by similar users
    recommendations = {}
    for similar_user, similarity_score in similar_users.items():
        user_ratings = rating_matrix.loc[similar_user]
        for product_id, rating in user_ratings.items():
            if rating >= 4 and rating_matrix.loc[user_id, product_id] == 0:
                if product_id not in recommendations:
                    recommendations[product_id] = 0
                recommendations[product_id] += rating * similarity_score
    
    # Sort and return top N
    sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    return [prod_id for prod_id, score in sorted_recs[:top_n]]

def get_content_based_recommendations(product_id, top_n=5):
    """Get recommendations based on product similarity"""
    
    if product_id not in product_similarity_df.index:
        return []
    
    similar_products = product_similarity_df[product_id].sort_values(ascending=False)[1:top_n+1]
    return similar_products.index.tolist()

def get_hybrid_recommendations(user_id, product_id=None, top_n=5):
    """Hybrid approach combining both methods"""
    
    collaborative_recs = get_collaborative_recommendations(user_id, top_n)
    
    if product_id:
        content_recs = get_content_based_recommendations(product_id, top_n)
        # Combine both (prioritize collaborative)
        hybrid_recs = collaborative_recs + [p for p in content_recs if p not in collaborative_recs]
        return hybrid_recs[:top_n]
    
    return collaborative_recs

# ==========================================
# 4. SAVE MODELS
# ==========================================
print("\n💾 Saving models and data...")

# Create models directory if not exists
os.makedirs('models', exist_ok=True)

# Save all necessary data
models_data = {
    'rating_matrix': rating_matrix,
    'user_similarity_df': user_similarity_df,
    'product_similarity_df': product_similarity_df,
    'products_df': products_df,
    'users_df': users_df,
    'interactions_df': interactions_df,
    'scaler': scaler
}

with open('models/recommendation_model.pkl', 'wb') as f:
    pickle.dump(models_data, f)

print("✅ Model saved to models/recommendation_model.pkl")

# ==========================================
# 5. TEST THE MODEL
# ==========================================
print("\n🧪 Testing the model...")

# Test with a random user
test_user = users_df['user_id'].iloc[0]
test_recommendations = get_hybrid_recommendations(test_user, top_n=5)

print(f"\n📊 Sample Recommendations for User {test_user}:")
for i, prod_id in enumerate(test_recommendations, 1):
    product_info = products_df[products_df['product_id'] == prod_id].iloc[0]
    print(f"   {i}. {product_info['product_name']} - ₹{product_info['price']} ({product_info['category']})")

print("\n✨ Model training complete!")
print("🎯 Ready for deployment!")