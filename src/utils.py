import re
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional


def parse_ingredients(ingredients_str: str) -> List[str]:
    """
    Parse ingredients from string format
    
    Parameters:
    ingredients_str (str): Ingredients string
    
    Returns:
    List[str]: List of individual ingredients
    """
    if pd.isna(ingredients_str) or not ingredients_str:
        return []
    
    # Convert to string
    text = str(ingredients_str)
    
    # Remove brackets if present
    text = re.sub(r"[\[\]']", "", text)
    
    # Split by commas
    ingredients = [i.strip() for i in text.split(',')]
    
    # Clean up each ingredient
    cleaned = []
    for ing in ingredients:
        # Remove product variation prefixes
        if ':' in ing:
            ing = ing.split(':', 1)[-1].strip()
        
        # Remove quotes
        ing = ing.strip('"').strip("'")
        
        if ing and len(ing) > 1:
            cleaned.append(ing.lower())
    
    return cleaned


def parse_highlights(highlights_str: str) -> List[str]:
    """
    Parse highlights from string format
    
    Parameters:
    highlights_str (str): Highlights string
    
    Returns:
    List[str]: List of highlights
    """
    if pd.isna(highlights_str) or not highlights_str:
        return []
    
    # Convert to string
    text = str(highlights_str)
    
    # Remove brackets and quotes
    text = re.sub(r"[\[\]']", "", text)
    
    # Split and clean
    highlights = [h.strip() for h in text.split(',') if h.strip()]
    
    return highlights


def clean_text(text: str) -> str:
    """
    Clean text for NLP processing
    
    Parameters:
    text (str): Raw text
    
    Returns:
    str: Cleaned text
    """
    if pd.isna(text):
        return ""
    
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Remove special characters and extra spaces
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def map_skin_type(skin_type: str) -> str:
    """
    Map skin type to standardized categories
    
    Parameters:
    skin_type (str): Raw skin type
    
    Returns:
    str: Standardized skin type
    """
    if pd.isna(skin_type):
        return "unknown"
    
    skin_type = str(skin_type).lower().strip()
    
    mapping = {
        'combination': 'combination',
        'combo': 'combination',
        'oily': 'oily',
        'dry': 'dry',
        'normal': 'normal',
        'sensitive': 'sensitive'
    }
    
    for key, value in mapping.items():
        if key in skin_type:
            return value
    
    return "unknown"


def get_price_range(price: float) -> str:
    """
    Categorize price into ranges
    
    Parameters:
    price (float): Product price
    
    Returns:
    str: Price range category
    """
    if pd.isna(price) or price == 0:
        return "unknown"
    
    if price < 20:
        return "budget"
    elif price < 40:
        return "mid_range"
    elif price < 80:
        return "premium"
    else:
        return "luxury"