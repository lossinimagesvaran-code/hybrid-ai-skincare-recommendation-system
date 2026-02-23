import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
from sklearn.preprocessing import StandardScaler, LabelEncoder


class SkincarePreprocessor:
    """Preprocess data for machine learning models"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        
    def create_user_features(self, reviews_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create user features from review history
        
        Parameters:
        reviews_df (pd.DataFrame): Reviews dataframe
        
        Returns:
        pd.DataFrame: User features
        """
        # Aggregate by user
        if 'author_id' in reviews_df.columns:
            user_col = 'author_id'
        else:
            # Use synthetic user
            reviews_df['synthetic_user'] = (
                reviews_df['skin_type'].fillna('unknown') + '_' +
                reviews_df.index.astype(str)
            )
            user_col = 'synthetic_user'
        
        user_features = reviews_df.groupby(user_col).agg({
            'rating': ['mean', 'count', 'std'],
            'helpfulness': 'mean',
            'product_id': lambda x: len(set(x))  # number of unique products reviewed
        }).reset_index()
        
        user_features.columns = [
            'user_id', 'avg_rating', 'review_count', 'rating_std',
            'avg_helpfulness', 'unique_products'
        ]
        
        # Add skin type if available
        skin_type_by_user = reviews_df.groupby(user_col)['skin_type_clean'].agg(
            lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
        ).reset_index()
        skin_type_by_user.columns = ['user_id', 'primary_skin_type']
        
        user_features = user_features.merge(
            skin_type_by_user, on='user_id', how='left'
        )
        
        return user_features
    
    def create_product_features(self, products_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create product features for modeling
        
        Parameters:
        products_df (pd.DataFrame): Products dataframe
        
        Returns:
        pd.DataFrame: Product features
        """
        features = products_df.copy()
        
        # Numerical features
        numeric_cols = ['price_usd', 'rating', 'reviews', 'loves_count']
        for col in numeric_cols:
            if col in features.columns:
                features[col] = features[col].fillna(0)
        
        # Create price per review (engagement metric)
        features['price_per_review'] = features['price_usd'] / (features['reviews'] + 1)
        features['loves_per_review'] = features['loves_count'] / (features['reviews'] + 1)
        
        # Encode categorical features
        categorical_cols = ['primary_category', 'secondary_category', 'brand_name']
        for col in categorical_cols:
            if col in features.columns:
                le = LabelEncoder()
                features[f'{col}_encoded'] = le.fit_transform(
                    features[col].fillna('unknown').astype(str)
                )
                self.label_encoders[col] = le
        
        # Create ingredient complexity score
        features['ingredient_count'] = features['ingredients_list'].apply(len)
        
        # Create highlight count
        features['highlight_count'] = features['highlights_list'].apply(len)
        
        self.feature_columns = [
            'price_usd', 'rating', 'reviews', 'loves_count',
            'price_per_review', 'loves_per_review',
            'ingredient_count', 'highlight_count',
            'primary_category_encoded', 'secondary_category_encoded',
            'brand_name_encoded'
        ]
        
        return features
    
    def normalize_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize numerical features
        
        Parameters:
        features_df (pd.DataFrame): Features dataframe
        
        Returns:
        pd.DataFrame: Normalized features
        """
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        normalized = features_df.copy()
        
        # Only normalize columns present in feature_columns
        cols_to_normalize = [c for c in self.feature_columns if c in numeric_cols]
        
        if cols_to_normalize:
            normalized[cols_to_normalize] = self.scaler.fit_transform(
                features_df[cols_to_normalize].fillna(0)
            )
        
        return normalized
    
    def create_interaction_matrix(self, reviews_df: pd.DataFrame, 
                                 products_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create user-item interaction matrix
        
        Parameters:
        reviews_df (pd.DataFrame): Reviews dataframe
        products_df (pd.DataFrame): Products dataframe
        
        Returns:
        pd.DataFrame: Interaction matrix
        """
        # Create user ID if not present
        if 'author_id' in reviews_df.columns:
            reviews_df['user_id'] = reviews_df['author_id']
        else:
            reviews_df['user_id'] = (
                reviews_df['skin_type'].fillna('unknown') + '_' +
                reviews_df.index.astype(str)
            )
        
        # Create interaction matrix (pivot table)
        interaction = reviews_df.pivot_table(
            index='user_id',
            columns='product_id',
            values='rating',
            fill_value=0
        )
        
        return interaction
    
    def prepare_training_data(self, reviews_df: pd.DataFrame,
                            products_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for training recommendation models
        
        Parameters:
        reviews_df (pd.DataFrame): Reviews dataframe
        products_df (pd.DataFrame): Products dataframe
        
        Returns:
        Tuple: (X, y) for training
        """
        # Create user features
        user_features = self.create_user_features(reviews_df)
        
        # Create product features
        product_features = self.create_product_features(products_df)
        
        # Merge with reviews to create training data
        if 'author_id' in reviews_df.columns:
            merged = reviews_df.merge(
                user_features, left_on='author_id', right_on='user_id', how='left'
            )
        else:
            merged = reviews_df.merge(
                user_features, left_on='synthetic_user', right_on='user_id', how='left'
            )
        
        merged = merged.merge(
            product_features, on='product_id', how='left'
        )
        
        # Select features
        feature_cols = []
        
        # Add user features
        user_feat_cols = ['avg_rating', 'review_count', 'rating_std', 
                          'avg_helpfulness', 'unique_products']
        feature_cols.extend([c for c in user_feat_cols if c in merged.columns])
        
        # Add product features
        feature_cols.extend([c for c in self.feature_columns if c in merged.columns])
        
        # Target is rating
        X = merged[feature_cols].fillna(0)
        y = merged['rating']
        
        return X, y