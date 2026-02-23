import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
from typing import List, Dict, Any, Optional


class ContentBasedRecommender:
    """Content-based filtering recommender"""
    
    def __init__(self, save_path: str = 'models/content_based'):
        """
        Initialize content-based recommender
        
        Parameters:
        save_path (str): Path to save/load models
        """
        self.save_path = save_path
        self.vectorizer = None
        self.similarity_matrix = None
        self.products = None
        self.product_indices = None
        self.scaler = MinMaxScaler()
        
        # Create directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)
    
    def fit(self, products_df: pd.DataFrame, text_column: str = 'combined_features'):
        """
        Fit the content-based model
        
        Parameters:
        products_df (pd.DataFrame): Products dataframe
        text_column (str): Column containing combined text features
        """
        print("\n" + "="*60)
        print("Training Content-Based Model")
        print("="*60)
        
        self.products = products_df.reset_index(drop=True)
        self.product_indices = pd.Series(
            self.products.index, 
            index=self.products['product_id']
        ).drop_duplicates()
        
        # Create TF-IDF vectors
        print(f"Creating TF-IDF vectors from {text_column}...")
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        tfidf_matrix = self.vectorizer.fit_transform(
            self.products[text_column].fillna('')
        )
        print(f"  TF-IDF matrix shape: {tfidf_matrix.shape}")
        
        # Compute cosine similarity
        print("Computing cosine similarity...")
        self.similarity_matrix = cosine_similarity(tfidf_matrix)
        print(f"  Similarity matrix shape: {self.similarity_matrix.shape}")
        
        print("✓ Content-based model trained successfully")
        
        return self
    
    def save(self):
        """Save the trained model"""
        model_path = os.path.join(self.save_path, 'content_based.pkl')
        joblib.dump({
            'vectorizer': self.vectorizer,
            'similarity_matrix': self.similarity_matrix,
            'product_indices': self.product_indices
        }, model_path)
        print(f"✓ Model saved to {model_path}")
    
    def load(self):
        """Load the trained model"""
        model_path = os.path.join(self.save_path, 'content_based.pkl')
        if os.path.exists(model_path):
            data = joblib.load(model_path)
            self.vectorizer = data['vectorizer']
            self.similarity_matrix = data['similarity_matrix']
            self.product_indices = data['product_indices']
            print(f"✓ Model loaded from {model_path}")
            return True
        return False
    
    def recommend_by_product(self, product_id: str, n_recommendations: int = 10,
                        price_range: Optional[str] = None) -> List[Dict]:
        """
        Get content-based recommendations based on a product
        
        Parameters:
        product_id (str): Reference product ID
        n_recommendations (int): Number of recommendations
        price_range (str): Filter by price range
        
        Returns:
        List[Dict]: Recommended products
        """
        if product_id not in self.product_indices:
            return []
        
        idx = self.product_indices[product_id]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N (excluding itself)
        sim_scores = sim_scores[1:n_recommendations+1]
        
        recommendations = []
        for i, score in sim_scores:
            product = self.products.iloc[i]
            
            # Apply price filter if specified
            if price_range:
                from .utils import get_price_range
                if get_price_range(product.get('price_usd', 0)) != price_range:
                    continue
            
            recommendations.append({
                'product_id': product.get('product_id', ''),
                'product_name': product.get('product_name', ''),
                'brand_name': product.get('brand_name', ''),
                'price': product.get('price_usd', 0),
                'similarity_score': float(score),
                'rating': product.get('rating', 0),
                'primary_category': product.get('primary_category', ''),
                'ingredients': product.get('ingredients_list', [])
            })
        
        return recommendations[:n_recommendations]
    
    def recommend_by_ingredients(self, ingredients: List[str], 
                                n_recommendations: int = 10) -> List[Dict]:
        """
        Get recommendations based on desired ingredients
        
        Parameters:
        ingredients (List[str]): List of desired ingredients
        n_recommendations (int): Number of recommendations
        
        Returns:
        List[Dict]: Recommended products
        """
        if self.products is None:
            return []
        
        # Score products based on ingredient matches
        scores = []
        for idx, product in self.products.iterrows():
            product_ingredients = product.get('ingredients_list', [])
            
            # Count matching ingredients
            matches = sum(1 for ing in ingredients if ing in product_ingredients)
            
            if matches > 0:
                scores.append((idx, matches / len(ingredients)))
        
        # Sort by match score
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for idx, score in scores[:n_recommendations]:
            product = self.products.iloc[idx]
            recommendations.append({
                'product_id': product['product_id'],
                'product_name': product['product_name'],
                'brand_name': product['brand_name'],
                'price': product['price_usd'],
                'match_score': float(score),
                'rating': product.get('rating', 0),
                'matching_ingredients': [
                    ing for ing in ingredients 
                    if ing in product.get('ingredients_list', [])
                ]
            })
        
        return recommendations
    
    def recommend_similar_by_skin_type(self, skin_type: str, 
                                      n_recommendations: int = 10) -> List[Dict]:
        """
        Get recommendations for a specific skin type
        
        Parameters:
        skin_type (str): Skin type (oily, dry, combination, sensitive, normal)
        n_recommendations (int): Number of recommendations
        
        Returns:
        List[Dict]: Recommended products
        """
        if self.products is None:
            return []
            
        # Keywords for different skin types
        skin_type_keywords = {
            'oily': ['oil control', 'mattifying', 'non-comedogenic', 'sebum'],
            'dry': ['hydrating', 'moisturizing', 'nourishing', 'rich'],
            'sensitive': ['soothing', 'calming', 'gentle', 'fragrance-free'],
            'combination': ['balanced', 'oil-free', 'lightweight'],
            'normal': ['daily', 'essential', 'basic']
        }
        
        keywords = skin_type_keywords.get(skin_type.lower(), [])
        
        # Score products based on keyword matches in highlights
        scores = []
        for idx, product in self.products.iterrows():
            highlights = product.get('highlights_list', [])
            text = ' '.join(highlights).lower()
            
            # Count keyword matches
            matches = sum(1 for kw in keywords if kw.lower() in text)
            
            if matches > 0:
                scores.append((idx, matches / len(keywords)))
        
        # Sort by score
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for idx, score in scores[:n_recommendations]:
            product = self.products.iloc[idx]
            recommendations.append({
                'product_id': product['product_id'],
                'product_name': product['product_name'],
                'brand_name': product['brand_name'],
                'price': product['price_usd'],
                'skin_type_match': float(score),
                'rating': product.get('rating', 0)
            })
        
        return recommendations