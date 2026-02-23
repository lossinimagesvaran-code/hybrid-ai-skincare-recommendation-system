import pandas as pd
import numpy as np
from textblob import TextBlob
from typing import List, Dict, Any, Tuple
import re
import os
import joblib


class SentimentAnalyzer:
    """Analyze sentiment from skincare reviews"""
    
    def __init__(self):
        """Initialize sentiment analyzer"""
        self.sentiment_cache = {}
        self.skin_type_keywords = {
            'oily': ['oily', 'greasy', 'shiny', 'sebum', 'shine'],
            'dry': ['dry', 'flaky', 'tight', 'dehydrated', 'parched'],
            'sensitive': ['sensitive', 'irritation', 'redness', 'burning', 'stinging'],
            'combination': ['combination', 't-zone', 'mixed'],
            'normal': ['normal', 'balanced', 'comfortable']
        }
        
        self.product_type_keywords = {
            'moisturizer': ['moisturizer', 'cream', 'lotion', 'hydrate'],
            'cleanser': ['cleanser', 'wash', 'face wash', 'cleanse'],
            'serum': ['serum', 'essence', 'ampoule'],
            'mask': ['mask', 'sheet mask', 'clay mask'],
            'sunscreen': ['sunscreen', 'spf', 'sun protection'],
            'toner': ['toner', 'astringent'],
            'eye cream': ['eye cream', 'under eye']
        }
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of a review text
        
        Parameters:
        text (str): Review text
        
        Returns:
        Dict: Sentiment analysis results
        """
        if pd.isna(text) or not text:
            return {
                'polarity': 0,
                'subjectivity': 0,
                'sentiment': 'neutral'
            }
        
        # Check cache
        if text in self.sentiment_cache:
            return self.sentiment_cache[text]
        
        # Analyze with TextBlob
        blob = TextBlob(str(text))
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Classify sentiment
        if polarity > 0.1:
            sentiment = 'positive'
        elif polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        result = {
            'polarity': float(polarity),
            'subjectivity': float(subjectivity),
            'sentiment': sentiment
        }
        
        # Cache result
        self.sentiment_cache[text] = result
        
        return result
    
    def extract_skin_type_mentions(self, text: str) -> List[str]:
        """
        Extract skin type mentions from text
        
        Parameters:
        text (str): Review text
        
        Returns:
        List[str]: Mentioned skin types
        """
        if pd.isna(text):
            return []
        
        text_lower = str(text).lower()
        mentioned = []
        
        for skin_type, keywords in self.skin_type_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    mentioned.append(skin_type)
                    break
        
        return list(set(mentioned))
    
    def extract_product_type(self, text: str) -> List[str]:
        """
        Extract product type mentions from text
        
        Parameters:
        text (str): Review text
        
        Returns:
        List[str]: Mentioned product types
        """
        if pd.isna(text):
            return []
        
        text_lower = str(text).lower()
        mentioned = []
        
        for ptype, keywords in self.product_type_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    mentioned.append(ptype)
                    break
        
        return list(set(mentioned))
    
    def extract_ingredient_sentiment(self, text: str, ingredients: List[str]) -> Dict[str, float]:
        """
        Extract sentiment for specific ingredients
        
        Parameters:
        text (str): Review text
        ingredients (List[str]): List of ingredients
        
        Returns:
        Dict: Ingredient sentiment scores
        """
        if pd.isna(text) or not ingredients:
            return {}
        
        text_lower = str(text).lower()
        sentences = re.split(r'[.!?]+', text_lower)
        
        ingredient_sentiment = {}
        
        for ingredient in ingredients:
            ingredient_lower = ingredient.lower()
            
            # Find sentences containing this ingredient
            relevant_sentences = [
                sent for sent in sentences 
                if ingredient_lower in sent
            ]
            
            if relevant_sentences:
                # Calculate average sentiment for these sentences
                sentiments = []
                for sent in relevant_sentences:
                    blob = TextBlob(sent)
                    sentiments.append(blob.sentiment.polarity)
                
                ingredient_sentiment[ingredient] = float(np.mean(sentiments))
        
        return ingredient_sentiment
    
    def analyze_reviews_batch(self, reviews_df: pd.DataFrame, 
                             text_column: str = 'full_review') -> pd.DataFrame:
        """
        Analyze sentiment for a batch of reviews
        
        Parameters:
        reviews_df (pd.DataFrame): Reviews dataframe
        text_column (str): Column containing review text
        
        Returns:
        pd.DataFrame: Reviews with sentiment analysis
        """
        df = reviews_df.copy()
        
        print(f"Analyzing sentiment for {len(df)} reviews...")
        
        # Analyze sentiment
        sentiment_results = df[text_column].fillna('').apply(self.analyze_sentiment)
        
        df['polarity'] = sentiment_results.apply(lambda x: x['polarity'])
        df['subjectivity'] = sentiment_results.apply(lambda x: x['subjectivity'])
        df['sentiment'] = sentiment_results.apply(lambda x: x['sentiment'])
        
        # Extract skin type mentions
        df['mentioned_skin_types'] = df[text_column].apply(self.extract_skin_type_mentions)
        
        # Extract product type mentions
        df['mentioned_product_types'] = df[text_column].apply(self.extract_product_type)
        
        print("✓ Sentiment analysis completed")
        
        return df
    
    def get_product_sentiment_summary(self, reviews_df: pd.DataFrame, 
                                     product_id: str) -> Dict[str, Any]:
        """
        Get sentiment summary for a specific product
        
        Parameters:
        reviews_df (pd.DataFrame): Reviews dataframe
        product_id (str): Product ID
        
        Returns:
        Dict: Sentiment summary
        """
        product_reviews = reviews_df[reviews_df['product_id'] == product_id]
        
        if len(product_reviews) == 0:
            return {}
        
        # Calculate sentiment distribution
        sentiment_counts = product_reviews['sentiment'].value_counts()
        
        # Average polarity
        avg_polarity = product_reviews['polarity'].mean()
        
        # Skin type mentions
        all_skin_mentions = []
        for mentions in product_reviews['mentioned_skin_types']:
            all_skin_mentions.extend(mentions)
        
        skin_type_counts = pd.Series(all_skin_mentions).value_counts().to_dict()
        
        # Product type mentions
        all_product_mentions = []
        for mentions in product_reviews['mentioned_product_types']:
            all_product_mentions.extend(mentions)
        
        product_type_counts = pd.Series(all_product_mentions).value_counts().to_dict()
        
        return {
            'product_id': product_id,
            'total_reviews': len(product_reviews),
            'avg_polarity': float(avg_polarity),
            'sentiment_distribution': sentiment_counts.to_dict(),
            'skin_type_mentions': skin_type_counts,
            'product_type_mentions': product_type_counts,
            'positive_reviews': int(sentiment_counts.get('positive', 0)),
            'negative_reviews': int(sentiment_counts.get('negative', 0)),
            'neutral_reviews': int(sentiment_counts.get('neutral', 0))
        }
    
    def recommend_based_on_sentiment(self, reviews_df: pd.DataFrame, 
                                    products_df: pd.DataFrame,
                                    n_recommendations: int = 10,
                                    min_reviews: int = 5) -> List[Dict]:
        """
        Recommend products based on sentiment analysis
        
        Parameters:
        reviews_df (pd.DataFrame): Reviews with sentiment analysis
        products_df (pd.DataFrame): Products dataframe
        n_recommendations (int): Number of recommendations
        min_reviews (int): Minimum number of reviews
        
        Returns:
        List[Dict]: Recommended products
        """
        # Calculate product sentiment scores
        product_scores = []
        
        for product_id in products_df['product_id'].unique():
            product_reviews = reviews_df[reviews_df['product_id'] == product_id]
            
            if len(product_reviews) < min_reviews:
                continue
            
            # Calculate sentiment score
            sentiment_score = product_reviews['polarity'].mean()
            
            # Weight by number of reviews
            review_weight = min(len(product_reviews) / 100, 1.0)
            weighted_score = sentiment_score * (0.7 + 0.3 * review_weight)
            
            product_scores.append({
                'product_id': product_id,
                'sentiment_score': float(sentiment_score),
                'weighted_score': float(weighted_score),
                'review_count': len(product_reviews),
                'positive_pct': (product_reviews['sentiment'] == 'positive').mean() * 100
            })
        
        # Sort by weighted score
        product_scores = sorted(product_scores, 
                               key=lambda x: x['weighted_score'], 
                               reverse=True)
        
        # Get product details
        recommendations = []
        for score_info in product_scores[:n_recommendations]:
            product = products_df[products_df['product_id'] == score_info['product_id']]
            if not product.empty:
                p = product.iloc[0]
                recommendations.append({
                    'product_id': score_info['product_id'],
                    'product_name': p.get('product_name', ''),
                    'brand_name': p.get('brand_name', ''),
                    'price': p.get('price_usd', 0),
                    'sentiment_score': score_info['sentiment_score'],
                    'positive_percentage': score_info['positive_pct'],
                    'review_count': score_info['review_count']
                })
        
        return recommendations