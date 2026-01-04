import streamlit as st
import requests
import pandas as pd
from PIL import Image
import json

# Page configuration
st.set_page_config(
    page_title="🛒 AI E-Commerce Platform",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Base URL
API_URL = "http://localhost:8000"

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        border-radius: 5px;
        padding: 0.5rem;
        font-weight: bold;
    }
    .product-card {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #f9f9f9;
    }
    .stat-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'selected_user' not in st.session_state:
    st.session_state.selected_user = None
if 'selected_category' not in st.session_state:
    st.session_state.selected_category = "All"

# Helper functions
@st.cache_data
def get_api_data(endpoint):
    """Fetch data from API"""
    try:
        response = requests.get(f"{API_URL}{endpoint}")
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"Error connecting to API: {e}")
        return None

def get_recommendations(user_id, product_id=None, top_n=5):
    """Get recommendations from API"""
    try:
        payload = {
            "user_id": user_id,
            "product_id": product_id,
            "top_n": top_n
        }
        response = requests.post(f"{API_URL}/recommendations", json=payload)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"Error getting recommendations: {e}")
        return None

def display_product_card(product):
    """Display a single product card"""
    with st.container():
        col1, col2 = st.columns([1, 3])
        
        with col1:
            # Placeholder for product image
            st.markdown("🖼️")
        
        with col2:
            st.markdown(f"### {product['product_name']}")
            st.markdown(f"**Category:** {product['category']} | **Brand:** {product['brand']}")
            st.markdown(f"**Price:** ₹{product['price']:,.2f}")
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Rating", f"⭐ {product['rating']}")
            with col_b:
                st.metric("Reviews", product['num_reviews'])
            with col_c:
                st.metric("Stock", product['stock'])
        
        st.markdown("---")

# ==========================================
# MAIN APP
# ==========================================

# Header
st.markdown("# 🛒 AI-Powered E-Commerce Platform")
st.markdown("### Personalized Product Recommendations using Machine Learning")

# Sidebar
with st.sidebar:
    st.markdown("## 🎯 Navigation")
    
    page = st.radio(
        "Select Page:",
        ["🏠 Home", "🔍 Browse Products", "✨ Get Recommendations", "📊 Analytics"]
    )
    
    st.markdown("---")
    
    # API Status Check
    api_status = get_api_data("/")
    if api_status:
        st.success("✅ API Connected")
    else:
        st.error("❌ API Disconnected")
    
    st.markdown("---")
    st.markdown("### 📌 About")
    st.info("""
    **Tech Stack:**
    - Backend: FastAPI
    - Frontend: Streamlit
    - ML: Collaborative + Content-based Filtering
    - Database: CSV (Pandas)
    """)

# ==========================================
# PAGE 1: HOME
# ==========================================
if page == "🏠 Home":
    st.markdown("## Welcome to AI E-Commerce! 👋")
    
    # Get stats
    stats = get_api_data("/stats")
    
    if stats:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class="stat-box">
                    <h2>{stats['total_products']}</h2>
                    <p>Total Products</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="stat-box">
                    <h2>{stats['total_users']}</h2>
                    <p>Active Users</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="stat-box">
                    <h2>{stats['total_interactions']}</h2>
                    <p>Interactions</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div class="stat-box">
                    <h2>{stats['avg_product_rating']}</h2>
                    <p>Avg Rating</p>
                </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 🚀 Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        #### 🤖 AI Recommendations
        Get personalized product suggestions based on your preferences and similar users.
        """)
    
    with col2:
        st.markdown("""
        #### 🔍 Smart Search
        Browse products by category, brand, price range, and more filters.
        """)
    
    with col3:
        st.markdown("""
        #### 📊 Real-time Analytics
        View statistics, trends, and insights about products and users.
        """)

# ==========================================
# PAGE 2: BROWSE PRODUCTS
# ==========================================
elif page == "🔍 Browse Products":
    st.markdown("## Browse Products 🛍️")
    
    # Get categories
    categories_data = get_api_data("/categories")
    categories = ["All"] + categories_data.get('categories', []) if categories_data else ["All"]
    
    # Filters
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_category = st.selectbox("Filter by Category:", categories)
    
    with col2:
        limit = st.slider("Number of products:", 5, 50, 20)
    
    # Get products
    endpoint = f"/products?limit={limit}"
    if selected_category != "All":
        endpoint += f"&category={selected_category}"
    
    products = get_api_data(endpoint)
    
    if products:
        st.markdown(f"### Showing {len(products)} products")
        
        for product in products:
            display_product_card(product)
    else:
        st.warning("No products found!")

# ==========================================
# PAGE 3: GET RECOMMENDATIONS
# ==========================================
elif page == "✨ Get Recommendations":
    st.markdown("## Get Personalized Recommendations 🎯")
    
    # Get users
    users = get_api_data("/users?limit=100")
    
    if users:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            user_options = [f"{u['user_id']} - {u['city']}, Age: {u['age']}" for u in users]
            selected_user_option = st.selectbox("Select User:", user_options)
            selected_user_id = selected_user_option.split(" - ")[0]
        
        with col2:
            top_n = st.slider("Number of recommendations:", 3, 10, 5)
        
        if st.button("🎯 Get Recommendations", type="primary"):
            with st.spinner("Finding best recommendations..."):
                recommendations = get_recommendations(selected_user_id, top_n=top_n)
                
                if recommendations and recommendations['recommendations']:
                    st.success(f"✅ Found {recommendations['count']} recommendations!")
                    
                    st.markdown("### 🌟 Recommended for You:")
                    
                    for product in recommendations['recommendations']:
                        display_product_card(product)
                else:
                    st.warning("No recommendations found for this user. Try another user!")
    else:
        st.error("Unable to load users from API!")

# ==========================================
# PAGE 4: ANALYTICS
# ==========================================
elif page == "📊 Analytics":
    st.markdown("## Platform Analytics 📈")
    
    stats = get_api_data("/stats")
    
    if stats:
        # Overview
        st.markdown("### 📊 Overview")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Products", stats['total_products'])
            st.metric("Total Categories", stats['categories'])
        
        with col2:
            st.metric("Total Users", stats['total_users'])
            st.metric("Total Reviews", f"{stats['total_reviews']:,}")
        
        with col3:
            st.metric("Total Interactions", stats['total_interactions'])
            st.metric("Avg Rating", f"⭐ {stats['avg_product_rating']}")
        
        st.markdown("---")
        
        # Products by category
        st.markdown("### 📦 Products by Category")
        products = get_api_data("/products?limit=100")
        
        if products:
            df = pd.DataFrame(products)
            category_counts = df['category'].value_counts()
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.bar_chart(category_counts)
            
            with col2:
                st.dataframe(category_counts)
        
        st.markdown("---")
        
        # Top rated products
        st.markdown("### ⭐ Top Rated Products")
        if products:
            top_rated = df.nlargest(10, 'rating')[['product_name', 'category', 'price', 'rating']]
            st.dataframe(top_rated, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>🚀 Built with FastAPI + Streamlit + Machine Learning</p>
        <p>💻 Final Year B.Tech CSE Project</p>
    </div>
""", unsafe_allow_html=True)