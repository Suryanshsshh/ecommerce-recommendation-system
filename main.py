from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import pandas as pd
from typing import List, Optional
import uvicorn

# Initialize FastAPI app
app = FastAPI(title="E-Commerce Recommendation API", version="1.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load ML model and data
print("🔄 Loading ML model...")
with open('models/recommendation_model.pkl', 'rb') as f:
    models_data = pickle.load(f)

rating_matrix = models_data['rating_matrix']
user_similarity_df = models_data['user_similarity_df']
product_similarity_df = models_data['product_similarity_df']
products_df = models_data['products_df']
users_df = models_data['users_df']
interactions_df = models_data['interactions_df']

print("✅ Model loaded successfully!")

# ==========================================
# RECOMMENDATION FUNCTIONS
# ==========================================

def get_collaborative_recommendations(user_id, top_n=5):
    """Get recommendations based on similar users"""
    if user_id not in rating_matrix.index:
        return []
    
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:11]
    recommendations = {}
    
    for similar_user, similarity_score in similar_users.items():
        user_ratings = rating_matrix.loc[similar_user]
        for product_id, rating in user_ratings.items():
            if rating >= 4 and rating_matrix.loc[user_id, product_id] == 0:
                if product_id not in recommendations:
                    recommendations[product_id] = 0
                recommendations[product_id] += rating * similarity_score
    
    sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    return [prod_id for prod_id, score in sorted_recs[:top_n]]

def get_content_based_recommendations(product_id, top_n=5):
    """Get recommendations based on product similarity"""
    if product_id not in product_similarity_df.index:
        return []
    
    similar_products = product_similarity_df[product_id].sort_values(ascending=False)[1:top_n+1]
    return similar_products.index.tolist()

def get_hybrid_recommendations(user_id, product_id=None, top_n=5):
    """Hybrid recommendations"""
    collaborative_recs = get_collaborative_recommendations(user_id, top_n)
    
    if product_id:
        content_recs = get_content_based_recommendations(product_id, top_n)
        hybrid_recs = collaborative_recs + [p for p in content_recs if p not in collaborative_recs]
        return hybrid_recs[:top_n]
    
    return collaborative_recs

# ==========================================
# PYDANTIC MODELS (Request/Response)
# ==========================================

class Product(BaseModel):
    product_id: str
    product_name: str
    category: str
    brand: str
    price: float
    stock: int
    rating: float
    num_reviews: int

class User(BaseModel):
    user_id: str
    age: int
    gender: str
    city: str
    join_date: str

class RecommendationRequest(BaseModel):
    user_id: str
    product_id: Optional[str] = None
    top_n: int = 5

# ==========================================
# API ENDPOINTS
# ==========================================

@app.get("/")
def root():
    """Root endpoint"""
    return {
        "message": "🛒 E-Commerce Recommendation API",
        "status": "running",
        "endpoints": {
            "products": "/products",
            "users": "/users",
            "recommendations": "/recommendations",
            "product_details": "/products/{product_id}",
            "similar_products": "/similar/{product_id}"
        }
    }

@app.get("/products", response_model=List[Product])
def get_products(category: Optional[str] = None, limit: int = 20):
    """Get all products or filter by category"""
    df = products_df.copy()
    
    if category:
        df = df[df['category'] == category]
    
    df = df.head(limit)
    return df.to_dict('records')

@app.get("/products/{product_id}", response_model=Product)
def get_product_details(product_id: str):
    """Get details of a specific product"""
    product = products_df[products_df['product_id'] == product_id]
    
    if product.empty:
        raise HTTPException(status_code=404, detail="Product not found")
    
    return product.iloc[0].to_dict()

@app.get("/users", response_model=List[User])
def get_users(limit: int = 20):
    """Get all users"""
    df = users_df.head(limit)
    return df.to_dict('records')

@app.get("/users/{user_id}", response_model=User)
def get_user_details(user_id: str):
    """Get details of a specific user"""
    user = users_df[users_df['user_id'] == user_id]
    
    if user.empty:
        raise HTTPException(status_code=404, detail="User not found")
    
    return user.iloc[0].to_dict()

@app.post("/recommendations")
def get_recommendations(request: RecommendationRequest):
    """Get personalized recommendations for a user"""
    user_id = request.user_id
    
    # Check if user exists
    if user_id not in users_df['user_id'].values:
        raise HTTPException(status_code=404, detail="User not found")
    
    # Get recommendations
    rec_ids = get_hybrid_recommendations(
        user_id, 
        request.product_id, 
        request.top_n
    )
    
    # Get product details
    recommendations = []
    for prod_id in rec_ids:
        product = products_df[products_df['product_id'] == prod_id]
        if not product.empty:
            recommendations.append(product.iloc[0].to_dict())
    
    return {
        "user_id": user_id,
        "recommendations": recommendations,
        "count": len(recommendations)
    }

@app.get("/similar/{product_id}")
def get_similar_products(product_id: str, top_n: int = 5):
    """Get similar products based on a product"""
    if product_id not in products_df['product_id'].values:
        raise HTTPException(status_code=404, detail="Product not found")
    
    similar_ids = get_content_based_recommendations(product_id, top_n)
    
    similar_products = []
    for prod_id in similar_ids:
        product = products_df[products_df['product_id'] == prod_id]
        if not product.empty:
            similar_products.append(product.iloc[0].to_dict())
    
    return {
        "product_id": product_id,
        "similar_products": similar_products,
        "count": len(similar_products)
    }

@app.get("/categories")
def get_categories():
    """Get all available categories"""
    categories = products_df['category'].unique().tolist()
    return {"categories": categories}

@app.get("/stats")
def get_stats():
    """Get overall statistics"""
    return {
        "total_products": len(products_df),
        "total_users": len(users_df),
        "total_interactions": len(interactions_df),
        "categories": products_df['category'].nunique(),
        "avg_product_rating": round(products_df['rating'].mean(), 2),
        "total_reviews": products_df['num_reviews'].sum()
    }

# ==========================================
# RUN SERVER
# ==========================================

if __name__ == "__main__":
    print("\n🚀 Starting FastAPI server...")
    print("📡 API will be available at: http://localhost:8000")
    print("📚 API docs at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)