import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import joblib
import os
from typing import List, Dict, Any, Optional


class CollaborativeRecommender:
    """Collaborative filtering recommender based on user preferences"""
    
    def __init__(self, save_path: str = 'models/collaborative'):
        """
        Initialize collaborative recommender
        
        Parameters:
        save_path (str): Path to save/load models
        """
        self.save_path = save_path
        self.user_item_matrix = None
        self.item_similarity = None
        self.user_similarity = None
        self.products = None
        self.reviews = None
        
        os.makedirs(save_path, exist_ok=True)
    
    def fit(self, reviews_df: pd.DataFrame, products_df: pd.DataFrame):
        """
        Fit the collaborative filtering model
        
        Parameters:
        reviews_df (pd.DataFrame): Reviews dataframe
        products_df (pd.DataFrame): Products dataframe
        """
        print("\n" + "="*60)
        print("Training Collaborative Filtering Model")
        print("="*60)
        
        self.reviews = reviews_df.copy()
        self.products = products_df.copy()
        
        # Create user-item matrix
        print("Creating user-item matrix...")
        
        # Use author_id as user identifier
        # If author_id not available, create synthetic users
        if 'author_id' in self.reviews.columns:
            user_col = 'author_id'
        else:
            # Create synthetic user IDs from skin type
            skin_type_col = 'skin_type_clean' if 'skin_type_clean' in self.reviews.columns else 'skin_type'
            if skin_type_col in self.reviews.columns:
                self.reviews['synthetic_user'] = (
                    self.reviews[skin_type_col].fillna('unknown') + '_' +
                    self.reviews['product_id'].astype(str)
                )
            else:
                # Fallback: create users based on product interactions
                self.reviews['synthetic_user'] = 'user_' + self.reviews.index.astype(str)
            user_col = 'synthetic_user'
        
        # Create pivot table
        self.user_item_matrix = self.reviews.pivot_table(
            index=user_col,
            columns='product_id',
            values='rating',
            aggfunc='mean',
            fill_value=0
        )
        
        print(f"  User-item matrix shape: {self.user_item_matrix.shape}")
        print(f"  Unique users: {len(self.user_item_matrix.index)}")
        print(f"  Unique products: {len(self.user_item_matrix.columns)}")
        
        # Compute item-item similarity
        print("Computing item-item similarity...")
        self.item_similarity = cosine_similarity(self.user_item_matrix.T)
        print(f"  Item similarity matrix shape: {self.item_similarity.shape}")
        
        # Compute user-user similarity
        print("Computing user-user similarity...")
        self.user_similarity = cosine_similarity(self.user_item_matrix)
        print(f"  User similarity matrix shape: {self.user_similarity.shape}")
        
        print("✓ Collaborative model trained successfully")
        
        return self
    
    def save(self):
        """Save the trained model"""
        model_path = os.path.join(self.save_path, 'collaborative.pkl')
        joblib.dump({
            'user_item_matrix': self.user_item_matrix,
            'item_similarity': self.item_similarity,
            'user_similarity': self.user_similarity
        }, model_path)
        print(f"✓ Model saved to {model_path}")
    
    def load(self):
        """Load the trained model"""
        model_path = os.path.join(self.save_path, 'collaborative.pkl')
        if os.path.exists(model_path):
            data = joblib.load(model_path)
            self.user_item_matrix = data['user_item_matrix']
            self.item_similarity = data['item_similarity']
            self.user_similarity = data['user_similarity']
            print(f"✓ Model loaded from {model_path}")
            return True
        return False
    
    def recommend_by_similar_users(self, user_id: str, n_recommendations: int = 10) -> List[Dict]:
        """
        Get recommendations based on similar users
        
        Parameters:
        user_id (str): User ID
        n_recommendations (int): Number of recommendations
        
        Returns:
        List[Dict]: Recommended products
        """
        if user_id not in self.user_item_matrix.index:
            return []
        
        # Get user index
        user_idx = self.user_item_matrix.index.get_loc(user_id)
        
        # Get similar users
        user_scores = list(enumerate(self.user_similarity[user_idx]))
        user_scores = sorted(user_scores, key=lambda x: x[1], reverse=True)
        
        # Skip the user itself
        similar_users = user_scores[1:11]
        
        # Get products rated by similar users
        recommendations = {}
        
        for similar_idx, similarity in similar_users:
            similar_user_id = self.user_item_matrix.index[similar_idx]
            user_ratings = self.user_item_matrix.loc[similar_user_id]
            
            # Get products this user rated highly (4+)
            liked_products = user_ratings[user_ratings >= 4].index.tolist()
            
            for product_id in liked_products:
                if product_id not in recommendations:
                    recommendations[product_id] = {
                        'score': 0,
                        'count': 0
                    }
                recommendations[product_id]['score'] += similarity
                recommendations[product_id]['count'] += 1
        
        # Calculate average scores
        for product_id in recommendations:
            recommendations[product_id]['avg_score'] = (
                recommendations[product_id]['score'] / recommendations[product_id]['count']
            )
        
        # Sort by average score
        sorted_recs = sorted(
            recommendations.items(),
            key=lambda x: x[1]['avg_score'],
            reverse=True
        )
        
        # Get product details
        result = []
        for product_id, scores in sorted_recs[:n_recommendations]:
            product = self.products[self.products['product_id'] == product_id]
            if not product.empty:
                p = product.iloc[0]
                result.append({
                    'product_id': product_id,
                    'product_name': p.get('product_name', ''),
                    'brand_name': p.get('brand_name', ''),
                    'price': p.get('price_usd', 0),
                    'recommendation_score': float(scores['avg_score']),
                    'similar_users_count': scores['count']
                })
        
        return result
    
    def recommend_by_item_similarity(self, product_id: str, n_recommendations: int = 10) -> List[Dict]:
        """
        Get recommendations based on item similarity
        
        Parameters:
        product_id (str): Reference product ID
        n_recommendations (int): Number of recommendations
        
        Returns:
        List[Dict]: Similar products
        """
        if product_id not in self.user_item_matrix.columns:
            return []
        
        # Get product index
        product_idx = self.user_item_matrix.columns.get_loc(product_id)
        
        # Get similar products
        sim_scores = list(enumerate(self.item_similarity[product_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Skip the product itself
        similar_products = sim_scores[1:n_recommendations+1]
        
        result = []
        for idx, score in similar_products:
            similar_product_id = self.user_item_matrix.columns[idx]
            product = self.products[self.products['product_id'] == similar_product_id]
            
            if not product.empty:
                p = product.iloc[0]
                result.append({
                    'product_id': similar_product_id,
                    'product_name': p.get('product_name', ''),
                    'brand_name': p.get('brand_name', ''),
                    'price': p.get('price_usd', 0),
                    'similarity_score': float(score),
                    'average_rating': self.user_item_matrix[similar_product_id].mean()
                })
        
        return result
    
    def get_popular_products(self, n_recommendations: int = 10, 
                           skin_type: Optional[str] = None) -> List[Dict]:
        """
        Get popular products overall or for a specific skin type
        
        Parameters:
        n_recommendations (int): Number of recommendations
        skin_type (str): Filter by skin type
        
        Returns:
        List[Dict]: Popular products
        """
        # Filter reviews by skin type if specified
        if skin_type and self.reviews is not None:
            from .utils import map_skin_type
            filtered_reviews = self.reviews[
                self.reviews['skin_type'].apply(map_skin_type) == skin_type
            ]
        else:
            filtered_reviews = self.reviews
        
        if filtered_reviews is None or len(filtered_reviews) == 0:
            return []
        
        # Calculate popularity score (combination of rating and count)
        product_stats = filtered_reviews.groupby('product_id').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        product_stats.columns = ['product_id', 'avg_rating', 'review_count']
        
        # Normalize scores
        max_count = product_stats['review_count'].max()
        product_stats['popularity_score'] = (
            0.7 * (product_stats['avg_rating'] / 5) + 
            0.3 * (product_stats['review_count'] / max_count if max_count > 0 else 0)
        )
        
        # Sort by popularity
        top_products = product_stats.sort_values('popularity_score', ascending=False)
        
        result = []
        for _, row in top_products.head(n_recommendations).iterrows():
            product = self.products[self.products['product_id'] == row['product_id']]
            if not product.empty:
                p = product.iloc[0]
                result.append({
                    'product_id': row['product_id'],
                    'product_name': p.get('product_name', ''),
                    'brand_name': p.get('brand_name', ''),
                    'price': p.get('price_usd', 0),
                    'average_rating': float(row['avg_rating']),
                    'review_count': int(row['review_count']),
                    'popularity_score': float(row['popularity_score'])
                })
        
        return result