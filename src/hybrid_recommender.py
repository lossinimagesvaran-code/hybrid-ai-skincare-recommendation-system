import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from .content_based import ContentBasedRecommender
from .collaborative import CollaborativeRecommender
from .sentiment_analyzer import SentimentAnalyzer
from .gemini_recommender import GeminiRecommender


class HybridRecommender:
    """Hybrid recommender combining multiple techniques"""
    
    def __init__(self, content_based: ContentBasedRecommender,
                 collaborative: CollaborativeRecommender,
                 sentiment: SentimentAnalyzer,
                 gemini: Optional[GeminiRecommender] = None):
        """
        Initialize hybrid recommender
        
        Parameters:
        content_based: Content-based recommender
        collaborative: Collaborative recommender
        sentiment: Sentiment analyzer
        gemini: Gemini recommender (optional)
        """
        self.content_based = content_based
        self.collaborative = collaborative
        self.sentiment = sentiment
        self.gemini = gemini
        
        self.products = None
        self.reviews = None
    
    def load_data(self, products_df: pd.DataFrame, reviews_df: pd.DataFrame):
        """Load product and review data"""
        self.products = products_df
        self.reviews = reviews_df
    
    def recommend_by_skin_type(self, skin_type: str, 
                               n_recommendations: int = 10,
                               price_range: Optional[str] = None,
                               use_gemini: bool = False) -> List[Dict]:
        """
        Get recommendations based on skin type
        
        Parameters:
        skin_type (str): User's skin type
        n_recommendations (int): Number of recommendations
        price_range (str): Price range filter
        use_gemini (bool): Whether to use Gemini for enhanced recommendations
        
        Returns:
        List[Dict]: Recommended products
        """
        recommendations = []
        
        # Get content-based recommendations for skin type
        content_recs = self.content_based.recommend_similar_by_skin_type(
            skin_type, n_recommendations * 2
        )
        
        # Get popular products for this skin type
        popular_recs = self.collaborative.get_popular_products(
            n_recommendations * 2, skin_type
        )
        
        # Combine with weights
        combined = {}
        
        # Add content-based with weight 0.6
        for rec in content_recs:
            product_id = rec['product_id']
            if product_id not in combined:
                combined[product_id] = {
                    'product': rec,
                    'score': 0
                }
            combined[product_id]['score'] += 0.6 * rec.get('skin_type_match', 0.5)
        
        # Add collaborative with weight 0.4
        for rec in popular_recs:
            product_id = rec['product_id']
            if product_id not in combined:
                combined[product_id] = {
                    'product': rec,
                    'score': 0
                }
            combined[product_id]['score'] += 0.4 * rec.get('popularity_score', 0.5)
        
        # Apply price filter
        if price_range:
            from .utils import get_price_range
            filtered = {}
            for product_id, data in combined.items():
                if get_price_range(data['product']['price']) == price_range:
                    filtered[product_id] = data
            combined = filtered
        
        # Sort by score
        sorted_recs = sorted(
            combined.items(),
            key=lambda x: x[1]['score'],
            reverse=True
        )
        
        # Convert to list
        for product_id, data in sorted_recs[:n_recommendations]:
            rec = data['product']
            rec['hybrid_score'] = data['score']
            rec['source'] = 'hybrid'
            recommendations.append(rec)
        
        # If Gemini is enabled, enhance recommendations
        if use_gemini and self.gemini:
            gemini_recs = self.gemini.get_recommendations(
                skin_type=skin_type,
                concerns=['general'],
                budget=price_range,
                n_recommendations=n_recommendations
            )
            
            # Add Gemini recommendations with special marker
            for rec in gemini_recs:
                rec['source'] = 'gemini_ai'
                recommendations.append(rec)
        
        return recommendations
    
    def recommend_by_product(self, product_id: str, 
                            n_recommendations: int = 10,
                            use_sentiment: bool = True) -> List[Dict]:
        """
        Get recommendations based on a product
        
        Parameters:
        product_id (str): Reference product ID
        n_recommendations (int): Number of recommendations
        use_sentiment (bool): Whether to incorporate sentiment analysis
        
        Returns:
        List[Dict]: Recommended products
        """
        # Get content-based recommendations
        content_recs = self.content_based.recommend_by_product(
            product_id, n_recommendations * 2
        )
        
        # Get collaborative recommendations
        collab_recs = self.collaborative.recommend_by_item_similarity(
            product_id, n_recommendations * 2
        )
        
        # Combine with weights
        combined = {}
        
        # Add content-based with weight 0.7
        for rec in content_recs:
            combined[rec['product_id']] = {
                'product': rec,
                'score': 0.7 * rec.get('similarity_score', 0.5)
            }
        
        # Add collaborative with weight 0.3
        for rec in collab_recs:
            if rec['product_id'] in combined:
                combined[rec['product_id']]['score'] += 0.3 * rec.get('similarity_score', 0.5)
            else:
                combined[rec['product_id']] = {
                    'product': rec,
                    'score': 0.3 * rec.get('similarity_score', 0.5)
                }
        
        # Incorporate sentiment if available
        if use_sentiment and self.reviews is not None:
            for product_id in combined:
                product_reviews = self.reviews[
                    self.reviews['product_id'] == product_id
                ]
                
                if len(product_reviews) > 0:
                    # Calculate sentiment bonus
                    polarity = product_reviews['polarity'].mean() if 'polarity' in product_reviews else 0
                    
                    # Add sentiment bonus (max 0.2)
                    sentiment_bonus = max(0, polarity) * 0.2
                    combined[product_id]['score'] += sentiment_bonus
        
        # Sort by score
        sorted_recs = sorted(
            combined.items(),
            key=lambda x: x[1]['score'],
            reverse=True
        )
        
        # Convert to list
        recommendations = []
        for product_id, data in sorted_recs[:n_recommendations]:
            rec = data['product']
            rec['hybrid_score'] = data['score']
            recommendations.append(rec)
        
        return recommendations
    
    def recommend_by_concerns(self, concerns: List[str],
                             skin_type: Optional[str] = None,
                             n_recommendations: int = 10) -> List[Dict]:
        """
        Get recommendations based on skin concerns
        
        Parameters:
        concerns (List[str]): List of skin concerns
        skin_type (str): User's skin type
        n_recommendations (int): Number of recommendations
        
        Returns:
        List[Dict]: Recommended products
        """
        # Keywords for common concerns
        concern_keywords = {
            'acne': ['acne', 'blemish', 'breakout', 'pimple', 'oil control'],
            'aging': ['aging', 'wrinkle', 'fine line', 'firm', 'lift'],
            'hyperpigmentation': ['dark spot', 'pigmentation', 'melasma', 'brightening'],
            'dehydration': ['hydrate', 'moisture', 'dry', 'dehydrated'],
            'redness': ['redness', 'sensitive', 'irritation', 'calming'],
            'pores': ['pore', 'minimize', 'enlarged'],
            'dullness': ['dull', 'glow', 'radiance', 'bright']
        }
        
        # Find relevant keywords
        relevant_keywords = []
        for concern in concerns:
            keywords = concern_keywords.get(concern.lower(), [])
            relevant_keywords.extend(keywords)
        
        if not relevant_keywords:
            return []
        
        # Score products based on keyword matches
        scores = []
        for idx, product in self.products.iterrows():
            highlights = ' '.join(product.get('highlights_list', [])).lower()
            name = str(product.get('product_name', '')).lower()
            
            # Count keyword matches
            matches = 0
            for kw in relevant_keywords:
                if kw in highlights or kw in name:
                    matches += 1
            
            if matches > 0:
                score = matches / len(relevant_keywords)
                
                # Adjust score based on skin type if provided
                if skin_type:
                    # Check if product is suitable for this skin type
                    if skin_type in highlights:
                        score *= 1.2
                
                scores.append((idx, score))
        
        # Sort by score
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        
        # Get recommendations
        recommendations = []
        for idx, score in scores[:n_recommendations]:
            product = self.products.iloc[idx]
            recommendations.append({
                'product_id': product['product_id'],
                'product_name': product['product_name'],
                'brand_name': product['brand_name'],
                'price': product['price_usd'],
                'concern_match_score': float(score),
                'rating': product.get('rating', 0),
                'primary_category': product.get('primary_category', '')
            })
        
        return recommendations
    
    def get_personalized_recommendations(self, user_profile: Dict[str, Any],
                                        n_recommendations: int = 10) -> List[Dict]:
        """
        Get fully personalized recommendations based on user profile
        
        Parameters:
        user_profile (Dict): User profile containing:
            - skin_type: str
            - concerns: List[str]
            - budget: str
            - preferred_products: List[str]
            - avoid_ingredients: List[str]
        n_recommendations (int): Number of recommendations
        
        Returns:
        List[Dict]: Personalized recommendations
        """
        skin_type = user_profile.get('skin_type', 'normal')
        concerns = user_profile.get('concerns', [])
        budget = user_profile.get('budget', 'mid_range')
        preferred_products = user_profile.get('preferred_products', [])
        avoid_ingredients = user_profile.get('avoid_ingredients', [])
        
        # Get recommendations from different methods
        skin_type_recs = self.recommend_by_skin_type(
            skin_type, n_recommendations * 2, budget
        )
        
        concern_recs = self.recommend_by_concerns(
            concerns, skin_type, n_recommendations * 2
        )
        
        # Combine with weights
        combined = {}
        
        # Add skin type based with weight 0.4
        for rec in skin_type_recs:
            product_id = rec['product_id']
            if product_id not in combined:
                combined[product_id] = {
                    'product': rec,
                    'score': 0
                }
            combined[product_id]['score'] += 0.4 * rec.get('hybrid_score', 0.5)
        
        # Add concern based with weight 0.4
        for rec in concern_recs:
            product_id = rec['product_id']
            if product_id in combined:
                combined[product_id]['score'] += 0.4 * rec.get('concern_match_score', 0.5)
            else:
                combined[product_id] = {
                    'product': rec,
                    'score': 0.4 * rec.get('concern_match_score', 0.5)
                }
        
        # Filter out products with avoid ingredients
        if avoid_ingredients:
            filtered = {}
            for product_id, data in combined.items():
                product_ingredients = data['product'].get('ingredients', [])
                
                # Check if any avoid ingredient is present
                avoid_found = any(
                    avoid.lower() in ' '.join(product_ingredients).lower()
                    for avoid in avoid_ingredients
                )
                
                if not avoid_found:
                    filtered[product_id] = data
            combined = filtered
        
        # Sort by score
        sorted_recs = sorted(
            combined.items(),
            key=lambda x: x[1]['score'],
            reverse=True
        )
        
        # Convert to list
        recommendations = []
        for product_id, data in sorted_recs[:n_recommendations]:
            rec = data['product']
            rec['personalized_score'] = data['score']
            recommendations.append(rec)
        
        return recommendations