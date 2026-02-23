import streamlit as st
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import SkincareDataLoader
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.sentiment_analyzer import SentimentAnalyzer
from src.gemini_recommender import GeminiRecommender
from src.hybrid_recommender import HybridRecommender


# Page config
st.set_page_config(
    page_title="Skincare Recommender AI",
    page_icon="🧴",
    layout="wide"
)


def load_data():
    """Load and preprocess data"""
    if 'data_loaded' not in st.session_state:
        with st.spinner("Loading skincare database..."):
            # Initialize data loader
            loader = SkincareDataLoader(
                product_path='data/productlist.csv',
                review_path='data/product_info.csv'
            )
            
            # Run pipeline
            if loader.run_pipeline():
                st.session_state.products = loader.products
                st.session_state.reviews = loader.reviews
                st.session_state.merged_data = loader.merged_data
                st.session_state.data_loaded = True
                st.success("✓ Data loaded successfully!")
            else:
                st.error("Failed to load data. Please check file paths.")
                st.stop()


def load_models():
    """Load or train recommendation models"""
    if 'models_loaded' not in st.session_state:
        with st.spinner("Loading AI models..."):
            # Initialize models
            content_based = ContentBasedRecommender()
            collaborative = CollaborativeRecommender()
            sentiment = SentimentAnalyzer()
            
            # Check if models exist
            content_exists = content_based.load()
            collab_exists = collaborative.load()
            
            if not content_exists:
                st.info("Training content-based model...")
                content_based.fit(st.session_state.products)
                content_based.save()
            
            if not collab_exists:
                st.info("Training collaborative model...")
                collaborative.fit(st.session_state.reviews, st.session_state.products)
                collaborative.save()
            
            # Analyze sentiment
            st.info("Analyzing review sentiment...")
            st.session_state.reviews = sentiment.analyze_reviews_batch(
                st.session_state.reviews
            )
            
            # Initialize Gemini
            try:
                gemini = GeminiRecommender()
                gemini.load_data(st.session_state.products, st.session_state.reviews)
                st.session_state.gemini_available = True
            except Exception as e:
                st.warning(f"Gemini AI not available: {e}")
                gemini = None
                st.session_state.gemini_available = False
            
            # Create hybrid recommender
            hybrid = HybridRecommender(content_based, collaborative, sentiment, gemini)
            hybrid.load_data(st.session_state.products, st.session_state.reviews)
            
            st.session_state.content_based = content_based
            st.session_state.collaborative = collaborative
            st.session_state.sentiment = sentiment
            st.session_state.hybrid = hybrid
            st.session_state.models_loaded = True
            st.success("✓ Models loaded successfully!")


def main():
    """Main Streamlit app"""
    
    st.title("🧴 Skincare Recommender AI")
    st.markdown("### Personalized skincare recommendations powered by AI")
    
    # Load data
    load_data()
    
    # Load models
    load_models()
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Personalized", "🔍 Search", "📊 Analytics", "🤖 Gemini AI"
    ])
    
    with tab1:
        st.header("Get Personalized Recommendations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            skin_type = st.selectbox(
                "Your Skin Type",
                options=["oily", "dry", "combination", "sensitive", "normal"],
                help="Select your primary skin type"
            )
            
            concerns = st.multiselect(
                "Skin Concerns",
                options=["acne", "aging", "hyperpigmentation", "dehydration", 
                        "redness", "pores", "dullness"],
                help="Select your main skin concerns"
            )
        
        with col2:
            budget = st.selectbox(
                "Budget Range",
                options=["budget", "mid_range", "premium", "luxury"],
                help="Select your preferred price range"
            )
            
            product_type = st.selectbox(
                "Product Type",
                options=["any", "moisturizer", "cleanser", "serum", "mask", 
                        "sunscreen", "toner", "eye cream"],
                help="Filter by product category"
            )
        
        avoid_ingredients = st.text_input(
            "Ingredients to Avoid (comma-separated)",
            placeholder="e.g., alcohol, fragrance, sulfates"
        )
        
        use_gemini = st.checkbox(
            "Use Gemini AI for enhanced recommendations",
            value=st.session_state.get('gemini_available', False)
        )
        
        if st.button("Get Recommendations", type="primary", use_container_width=True):
            if not concerns:
                st.warning("Please select at least one skin concern.")
            else:
                # Parse avoid ingredients
                avoid_list = [i.strip() for i in avoid_ingredients.split(',') 
                             if i.strip()] if avoid_ingredients else []
                
                # Create user profile
                user_profile = {
                    'skin_type': skin_type,
                    'concerns': concerns,
                    'budget': budget,
                    'preferred_products': [product_type] if product_type != 'any' else [],
                    'avoid_ingredients': avoid_list
                }
                
                with st.spinner("Finding the perfect products for you..."):
                    if use_gemini and st.session_state.get('gemini_available'):
                        # Use Gemini for personalized recommendations
                        gemini_recs = st.session_state.hybrid.gemini.get_recommendations(
                            skin_type=skin_type,
                            concerns=concerns,
                            budget=budget,
                            product_type=product_type if product_type != 'any' else None,
                            avoid_ingredients=avoid_list,
                            n_recommendations=10
                        )
                        recommendations = gemini_recs
                        source = "Gemini AI"
                    else:
                        # Use hybrid recommender
                        recommendations = st.session_state.hybrid.get_personalized_recommendations(
                            user_profile, n_recommendations=10
                        )
                        source = "Hybrid Model"
                
                st.success(f"Found {len(recommendations)} recommendations using {source}!")
                
                # Display recommendations
                for i, rec in enumerate(recommendations, 1):
                    with st.expander(f"{i}. {rec.get('product_name', 'Product')} - {rec.get('brand_name', '')}"):
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            st.markdown(f"**Price:** ${rec.get('price', 0):.2f}")
                            if 'rating' in rec:
                                st.markdown(f"**Rating:** {rec['rating']:.1f} ⭐")
                            
                            if 'skin_type_match' in rec:
                                st.progress(rec['skin_type_match'], "Match Score")
                        
                        with col2:
                            if 'reason' in rec:
                                st.markdown("**Why this product:**")
                                st.write(rec['reason'])
                            
                            if 'key_ingredients' in rec and rec['key_ingredients']:
                                st.markdown("**Key Ingredients:**")
                                st.write(", ".join(rec['key_ingredients'][:5]))
    
    with tab2:
        st.header("Search Products")
        
        search_query = st.text_input("Search by product name or brand", 
                                     placeholder="e.g., moisturizer, La Roche-Posay")
        
        if search_query:
            # Simple search
            mask = (
                st.session_state.products['product_name'].str.contains(search_query, case=False, na=False) |
                st.session_state.products['brand_name'].str.contains(search_query, case=False, na=False)
            )
            
            results = st.session_state.products[mask].head(20)
            
            if len(results) > 0:
                st.success(f"Found {len(results)} products")
                
                for _, product in results.iterrows():
                    with st.expander(f"{product['product_name']} - {product['brand_name']}"):
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown(f"**Price:** ${product['price_usd']:.2f}")
                            st.markdown(f"**Rating:** {product['rating']:.1f} ⭐ ({product['reviews']} reviews)")
                            st.markdown(f"**Category:** {product['primary_category']}")
                        
                        with col2:
                            st.markdown("**Highlights:**")
                            highlights = product.get('highlights_list', [])
                            for h in highlights[:5]:
                                st.markdown(f"- {h}")
                        
                        # Similar products button
                        if st.button(f"Find Similar", key=f"similar_{product['product_id']}"):
                            similar = st.session_state.hybrid.recommend_by_product(
                                product['product_id'], n_recommendations=5
                            )
                            
                            st.markdown("**Similar Products:**")
                            for sim in similar:
                                st.markdown(f"- {sim['product_name']} (Score: {sim.get('similarity_score', 0):.2f})")
            else:
                st.info("No products found matching your search.")
    
    with tab3:
        st.header("Analytics & Insights")
        
        # Popular products
        st.subheader("🔥 Most Popular Products")
        popular = st.session_state.collaborative.get_popular_products(n_recommendations=10)
        
        for i, product in enumerate(popular, 1):
            st.markdown(f"{i}. **{product['product_name']}** - {product['brand_name']}")
            st.caption(f"⭐ {product['average_rating']:.1f} ({product['review_count']} reviews)")
        
        # Sentiment overview
        st.subheader("📈 Sentiment Overview")
        
        if st.session_state.reviews is not None:
            sentiment_counts = st.session_state.reviews['sentiment'].value_counts()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Positive Reviews", sentiment_counts.get('positive', 0))
            with col2:
                st.metric("Neutral Reviews", sentiment_counts.get('neutral', 0))
            with col3:
                st.metric("Negative Reviews", sentiment_counts.get('negative', 0))
            
            # Show sentiment by skin type
            st.subheader("Reviews by Skin Type")
            skin_type_counts = st.session_state.reviews['skin_type_clean'].value_counts()
            st.bar_chart(skin_type_counts)
    
    with tab4:
        st.header("🤖 Gemini AI Skincare Consultant")
        
        if not st.session_state.get('gemini_available', False):
            st.warning("Gemini AI is not configured. Please add your API key to .env file.")
            st.code("GEMINI_API_KEY=your_api_key_here")
        
        else:
            consultation_type = st.radio(
                "What would you like help with?",
                ["Product Recommendations", "Ingredient Analysis", "Routine Advice", "Product Comparison"]
            )
            
            if consultation_type == "Product Recommendations":
                col1, col2 = st.columns(2)
                
                with col1:
                    skin_type = st.selectbox(
                        "Skin Type",
                        ["oily", "dry", "combination", "sensitive", "normal"],
                        key="gemini_skin"
                    )
                    
                    concerns = st.multiselect(
                        "Concerns",
                        ["acne", "aging", "hyperpigmentation", "dehydration", 
                         "redness", "pores", "dullness"],
                        key="gemini_concerns"
                    )
                
                with col2:
                    budget = st.selectbox(
                        "Budget",
                        ["budget", "mid_range", "premium", "luxury"],
                        key="gemini_budget"
                    )
                    
                    product_type = st.selectbox(
                        "Product Type",
                        ["moisturizer", "cleanser", "serum", "mask", "sunscreen", "toner", "eye cream"],
                        key="gemini_product"
                    )
                
                if st.button("Get AI Recommendations", key="gemini_rec"):
                    with st.spinner("Consulting Gemini AI..."):
                        recs = st.session_state.hybrid.gemini.get_recommendations(
                            skin_type=skin_type,
                            concerns=concerns,
                            budget=budget,
                            product_type=product_type
                        )
                        
                        for i, rec in enumerate(recs, 1):
                            st.markdown(f"### {i}. {rec.get('product_name', 'Product')}")
                            st.markdown(f"**Brand:** {rec.get('brand', 'Unknown')}")
                            st.markdown(f"**Why:** {rec.get('reason', '')}")
                            
                            if rec.get('key_ingredients'):
                                st.markdown(f"**Key Ingredients:** {', '.join(rec['key_ingredients'])}")
                            
                            st.markdown("---")
            
            elif consultation_type == "Ingredient Analysis":
                ingredient = st.text_input("Enter ingredient name", 
                                          placeholder="e.g., niacinamide, retinol, hyaluronic acid")
                
                if ingredient and st.button("Analyze", key="analyze_ingredient"):
                    with st.spinner("Analyzing ingredient..."):
                        analysis = st.session_state.hybrid.gemini.analyze_ingredient(ingredient)
                        
                        if isinstance(analysis, dict):
                            if 'error' in analysis:
                                st.error(analysis['error'])
                            else:
                                st.json(analysis)
                        else:
                            st.write(analysis)
            
            elif consultation_type == "Routine Advice":
                col1, col2 = st.columns(2)
                
                with col1:
                    skin_type = st.selectbox(
                        "Skin Type",
                        ["oily", "dry", "combination", "sensitive", "normal"],
                        key="routine_skin"
                    )
                
                with col2:
                    concerns = st.multiselect(
                        "Concerns",
                        ["acne", "aging", "hyperpigmentation", "dehydration", 
                         "redness", "pores", "dullness"],
                        key="routine_concerns"
                    )
                
                budget = st.selectbox(
                    "Budget",
                    ["budget", "mid_range", "premium", "luxury"],
                    key="routine_budget"
                )
                
                if st.button("Get Routine Advice", key="routine_advice"):
                    with st.spinner("Creating your personalized routine..."):
                        advice = st.session_state.hybrid.gemini.get_routine_advice(
                            skin_type=skin_type,
                            concerns=concerns,
                            budget=budget
                        )
                        st.markdown(advice)
            
            elif consultation_type == "Product Comparison":
                # Get product names for comparison
                product_names = st.multiselect(
                    "Select products to compare",
                    options=st.session_state.products['product_name'].head(50).tolist(),
                    max_selections=3
                )
                
                if len(product_names) >= 2 and st.button("Compare", key="compare"):
                    with st.spinner("Comparing products..."):
                        comparison = st.session_state.hybrid.gemini.compare_products(product_names)
                        st.markdown(comparison)


if __name__ == "__main__":
    main()