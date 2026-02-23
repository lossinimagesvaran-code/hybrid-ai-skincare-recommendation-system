import pandas as pd
import numpy as np
import os
from typing import Tuple, Dict, Optional
from .utils import parse_ingredients, parse_highlights, clean_text


class SkincareDataLoader:
    """Load and prepare skincare product and review data"""
    
    def __init__(self, product_path: str = 'data/productlist.csv', 
                 review_path: str = 'data/product_info.csv'):
        """
        Initialize data loader
        
        Parameters:
        product_path (str): Path to product list CSV
        review_path (str): Path to product info/reviews CSV
        """
        self.product_path = product_path
        self.review_path = review_path
        self.products = None
        self.reviews = None
        self.merged_data = None
        
    def load_data(self) -> bool:
        """Load both datasets"""
        try:
            # Load products
            self.products = pd.read_csv(self.product_path)
            print(f"✓ Loaded {len(self.products)} products")
            
            # Load reviews
            self.reviews = pd.read_csv(self.review_path)
            print(f"✓ Loaded {len(self.reviews)} reviews")
            
            return True
            
        except FileNotFoundError as e:
            print(f"✗ Error loading data: {e}")
            return False
    
    def explore_data(self):
        """Perform basic data exploration"""
        print("\n" + "="*60)
        print("Data Exploration")
        print("="*60)
        
        if self.products is not None:
            print(f"\nProducts dataset shape: {self.products.shape}")
            print(f"Products columns: {list(self.products.columns)}")
            print(f"\nSample products:")
            # Use correct column names
            cols = [c for c in ['product_ID', 'product_name', 'product_brand', 
                                'price', 'product_type'] if c in self.products.columns]
            print(self.products[cols].head())
        
        if self.reviews is not None:
            print(f"\nReviews dataset shape: {self.reviews.shape}")
            print(f"Reviews columns: {list(self.reviews.columns)}")
            print(f"\nSample reviews:")
            review_cols = [c for c in ['product_id', 'rating', 'skin_type', 'review_text'] 
                          if c in self.reviews.columns]
            if review_cols:
                print(self.reviews[review_cols].head())
    
    def preprocess_products(self):
        """Preprocess product data"""
        if self.products is None:
            return None
        
        print("\nPreprocessing products...")
        
        # Make a copy
        df = self.products.copy()
        
        # Rename columns to match expected names
        column_mapping = {
            'product_ID': 'product_id',
            'product_brand': 'brand_name',
            'price': 'price_usd',
            'product_type': 'primary_category'
        }
        
        # Rename only columns that exist
        rename_dict = {old: new for old, new in column_mapping.items() 
                      if old in df.columns}
        df = df.rename(columns=rename_dict)
        
        # Add missing columns if needed
        if 'product_id' not in df.columns and 'product_ID' in self.products.columns:
            df['product_id'] = self.products['product_ID']
        
        # Ensure product_id is string type for consistent merging
        if 'product_id' in df.columns:
            df['product_id'] = df['product_id'].astype(str)
        
        # Parse ingredients
        print("  Parsing ingredients...")
        if 'product_description' in df.columns:
            df['ingredients_list'] = df['product_description'].apply(parse_ingredients)
            df['ingredients_text'] = df['ingredients_list'].apply(
                lambda x: ' '.join(x) if x else ''
            )
        else:
            df['ingredients_list'] = [[] for _ in range(len(df))]
            df['ingredients_text'] = ''
        
        # Create highlights list (from product_type if available)
        if 'primary_category' in df.columns:
            df['highlights_list'] = df['primary_category'].apply(
                lambda x: [str(x)] if pd.notna(x) else []
            )
        else:
            df['highlights_list'] = [[] for _ in range(len(df))]
        
        df['highlights_text'] = df['highlights_list'].apply(
            lambda x: ' '.join(x) if x else ''
        )
        
        # Clean product name
        df['product_name_clean'] = df['product_name'].apply(clean_text)
        
        # Create combined text for content-based filtering
        print("  Creating combined text features...")
        df['combined_features'] = (
            df['product_name_clean'] + ' ' +
            df.get('brand_name', '').fillna('').apply(clean_text) + ' ' +
            df['ingredients_text'] + ' ' +
            df['highlights_text']
        )
        
        # Fill missing values
        df['price_usd'] = pd.to_numeric(df['price_usd'], errors='coerce').fillna(0)
        df['rating'] = 0  # Default rating
        df['reviews'] = 0
        df['loves_count'] = 0
        
        print(f"✓ Products preprocessed: {len(df)} rows")
        
        self.products = df
        return df
    
    def preprocess_reviews(self):
        """Preprocess review data"""
        if self.reviews is None:
            return None
        
        print("\nPreprocessing reviews...")
        
        # Make a copy
        df = self.reviews.copy()
        
        # Rename columns to match expected names
        column_mapping = {
            'author_id': 'author_id',
            'product_id': 'product_id',
            'rating': 'rating',
            'review_text': 'review_text',
            'review_title': 'review_title',
            'skin_type': 'skin_type'
        }
        
        # Rename only columns that exist
        rename_dict = {old: new for old, new in column_mapping.items() 
                      if old in df.columns}
        df = df.rename(columns=rename_dict)
        
        # Ensure product_id is string type for consistent merging
        if 'product_id' in df.columns:
            df['product_id'] = df['product_id'].astype(str)
        
        # Clean text fields
        print("  Cleaning text fields...")
        if 'review_text' in df.columns:
            df['review_text_clean'] = df['review_text'].fillna('').apply(clean_text)
        else:
            df['review_text_clean'] = ''
            
        if 'review_title' in df.columns:
            df['review_title_clean'] = df['review_title'].fillna('').apply(clean_text)
        else:
            df['review_title_clean'] = ''
        
        # Combine review text
        df['full_review'] = df['review_title_clean'] + ' ' + df['review_text_clean']
        
        # Clean skin type
        from .utils import map_skin_type
        if 'skin_type' in df.columns:
            df['skin_type_clean'] = df['skin_type'].apply(map_skin_type)
        else:
            df['skin_type_clean'] = 'unknown'
        
        # Calculate helpfulness ratio
        if 'helpfulness' in df.columns:
            df['helpfulness_ratio'] = df['helpfulness'].fillna(0)
        else:
            df['helpfulness_ratio'] = 0
        
        print(f"✓ Reviews preprocessed: {len(df)} rows")
        
        self.reviews = df
        return df
    
    def merge_datasets(self):
        """Merge product and review data"""
        if self.products is None or self.reviews is None:
            return None
        
        print("\nMerging datasets...")
        
        # Merge on product_id
        merge_cols = ['product_id', 'product_name', 'brand_name', 
                     'price_usd', 'primary_category', 'ingredients_list', 
                     'highlights_list']
        existing_cols = [c for c in merge_cols if c in self.products.columns]
        
        self.merged_data = self.reviews.merge(
            self.products[existing_cols],
            on='product_id',
            how='left'
        )
        
        print(f"✓ Merged dataset shape: {self.merged_data.shape}")
        
        return self.merged_data
    
    def get_product_summary(self, product_id: str = None) -> pd.DataFrame:
        """
        Get summary statistics for products
        
        Parameters:
        product_id (str): Optional specific product ID
        
        Returns:
        pd.DataFrame: Product summary
        """
        if product_id and 'product_id' in self.products.columns:
            return self.products[self.products['product_id'] == product_id]
        
        # Aggregate reviews by product
        if self.reviews is not None and 'product_id' in self.reviews.columns:
            review_stats = self.reviews.groupby('product_id').agg({
                'rating': ['mean', 'count'],
                'skin_type_clean': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
            }).reset_index()
            review_stats.columns = ['product_id', 'avg_rating', 'review_count', 'most_common_skin_type']
            
            # Merge with products
            if 'product_id' in self.products.columns:
                summary = self.products.merge(review_stats, on='product_id', how='left')
            else:
                summary = self.products.copy()
                summary['avg_rating'] = summary.get('rating', 0)
                summary['review_count'] = 0
                summary['most_common_skin_type'] = 'unknown'
        else:
            summary = self.products.copy()
            summary['avg_rating'] = summary.get('rating', 0)
            summary['review_count'] = 0
            summary['most_common_skin_type'] = 'unknown'
        
        return summary
    
    def run_pipeline(self):
        """Run the complete data loading and preprocessing pipeline"""
        print("="*60)
        print("Skincare Recommender - Data Pipeline")
        print("="*60)
        
        # Load data
        if not self.load_data():
            return False
        
        # Explore data
        self.explore_data()
        
        # Preprocess products
        self.preprocess_products()
        
        # Preprocess reviews
        self.preprocess_reviews()
        
        # Merge datasets
        self.merge_datasets()
        
        print("\n" + "="*60)
        print("✓ Data pipeline completed successfully")
        print("="*60)
        
        return True