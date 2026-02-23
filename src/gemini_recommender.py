import os
import google.generativeai as genai
from dotenv import load_dotenv
import pandas as pd
import json
from typing import List, Dict, Any, Optional
import time

# Load environment variables
load_dotenv()


class GeminiRecommender:
    """Skincare recommender using Google's Gemini API"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Gemini recommender
        
        Parameters:
        api_key (str): Gemini API key
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required. Set it in .env file.")
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        
        self.products_df = None
        self.reviews_df = None
        
        # System prompt for skincare recommendations
        self.system_prompt = """
        You are an expert skincare consultant with deep knowledge of ingredients, 
        skin types, and product formulations. Your task is to provide personalized 
        skincare product recommendations based on the user's skin type, concerns, 
        and preferences.
        
        Consider the following factors:
        - Skin type (oily, dry, combination, sensitive, normal)
        - Skin concerns (acne, aging, hyperpigmentation, dehydration, etc.)
        - Ingredient preferences or sensitivities
        - Budget range
        - Product category preferences
        
        Provide recommendations that are:
        1. Personalized to the user's specific needs
        2. Evidence-based with ingredient rationale
        3. Practical and actionable
        4. Within the user's constraints
        
        Format your response as a JSON array with the following structure:
        [
            {
                "product_name": "Product Name",
                "brand": "Brand Name",
                "reason": "Why this product is recommended",
                "key_ingredients": ["ingredient1", "ingredient2"],
                "skin_types": ["oily", "combination"],
                "price_range": "mid_range"
            }
        ]
        """
    
    def load_data(self, products_df: pd.DataFrame, reviews_df: pd.DataFrame = None):
        """Load product and review data"""
        self.products_df = products_df
        self.reviews_df = reviews_df
        print(f"✓ Loaded {len(products_df)} products into Gemini recommender")
    
    def _create_prompt(self, skin_type: str, concerns: List[str], 
                      budget: Optional[str] = None,
                      product_type: Optional[str] = None,
                      avoid_ingredients: Optional[List[str]] = None) -> str:
        """
        Create prompt for Gemini
        
        Parameters:
        skin_type (str): User's skin type
        concerns (List[str]): List of skin concerns
        budget (str): Budget range
        product_type (str): Preferred product type
        avoid_ingredients (List[str]): Ingredients to avoid
        
        Returns:
        str: Formatted prompt
        """
        prompt = f"User Profile:\n"
        prompt += f"- Skin Type: {skin_type}\n"
        prompt += f"- Concerns: {', '.join(concerns)}\n"
        
        if budget:
            prompt += f"- Budget: {budget}\n"
        
        if product_type:
            prompt += f"- Looking for: {product_type}\n"
        
        if avoid_ingredients:
            prompt += f"- Avoid: {', '.join(avoid_ingredients)}\n"
        
        prompt += "\nBased on this profile, recommend 5-10 skincare products. "
        prompt += "Include the reason for each recommendation and key ingredients. "
        prompt += "Format as JSON array."
        
        return prompt
    
    def _parse_response(self, response_text: str) -> List[Dict]:
        """
        Parse Gemini response to extract recommendations
        
        Parameters:
        response_text (str): Raw response from Gemini
        
        Returns:
        List[Dict]: Parsed recommendations
        """
        try:
            # Try to find JSON array in response
            start = response_text.find('[')
            end = response_text.rfind(']') + 1
            
            if start >= 0 and end > start:
                json_str = response_text[start:end]
                recommendations = json.loads(json_str)
                return recommendations
            else:
                # If no JSON found, create structured response from text
                return [{
                    "product_name": "Based on your profile",
                    "brand": "AI Recommendation",
                    "reason": response_text[:200],
                    "key_ingredients": [],
                    "skin_types": [skin_type],
                    "price_range": "various"
                }]
        except json.JSONDecodeError:
            # If JSON parsing fails, return text as is
            return [{
                "product_name": "AI Recommendation",
                "brand": "Gemini AI",
                "reason": response_text,
                "key_ingredients": [],
                "skin_types": [],
                "price_range": "unknown"
            }]
    
    def get_recommendations(self, skin_type: str, concerns: List[str],
                           budget: Optional[str] = None,
                           product_type: Optional[str] = None,
                           avoid_ingredients: Optional[List[str]] = None,
                           n_recommendations: int = 5) -> List[Dict]:
        """
        Get personalized recommendations from Gemini
        
        Parameters:
        skin_type (str): User's skin type
        concerns (List[str]): List of skin concerns
        budget (str): Budget range
        product_type (str): Preferred product type
        avoid_ingredients (List[str]): Ingredients to avoid
        n_recommendations (int): Number of recommendations
        
        Returns:
        List[Dict]: Personalized recommendations
        """
        # Create prompt
        prompt = self._create_prompt(
            skin_type, concerns, budget, product_type, avoid_ingredients
        )
        
        try:
            # Get response from Gemini
            response = self.model.generate_content(
                f"{self.system_prompt}\n\nUser Request: {prompt}"
            )
            
            # Parse response
            recommendations = self._parse_response(response.text)
            
            # Limit to requested number
            return recommendations[:n_recommendations]
            
        except Exception as e:
            print(f"Error getting Gemini recommendations: {e}")
            return [{
                "product_name": "Error",
                "brand": "AI Service",
                "reason": f"Could not generate recommendations: {str(e)}",
                "key_ingredients": [],
                "skin_types": [skin_type],
                "price_range": "unknown"
            }]
    
    def analyze_ingredient(self, ingredient: str) -> Dict[str, Any]:
        """
        Get detailed analysis of an ingredient using Gemini
        
        Parameters:
        ingredient (str): Ingredient name
        
        Returns:
        Dict: Ingredient analysis
        """
        prompt = f"""
        Provide a detailed analysis of the skincare ingredient: {ingredient}
        
        Include:
        1. Main benefits for skin
        2. Best suited skin types
        3. Potential concerns or side effects
        4. Common product types it's found in
        5. Scientific evidence level
        
        Format as JSON with keys: benefits, best_for, concerns, common_products, evidence_level
        """
        
        try:
            response = self.model.generate_content(prompt)
            
            # Try to parse JSON
            try:
                start = response.text.find('{')
                end = response.text.rfind('}') + 1
                if start >= 0 and end > start:
                    return json.loads(response.text[start:end])
            except:
                pass
            
            # Return text if JSON parsing fails
            return {
                "ingredient": ingredient,
                "analysis": response.text
            }
            
        except Exception as e:
            return {
                "ingredient": ingredient,
                "error": str(e)
            }
    
    def compare_products(self, product_names: List[str]) -> str:
        """
        Compare multiple products using Gemini
        
        Parameters:
        product_names (List[str]): List of product names to compare
        
        Returns:
        str: Comparison analysis
        """
        prompt = f"""
        Compare and contrast the following skincare products:
        {', '.join(product_names)}
        
        Provide a detailed comparison covering:
        1. Key ingredients
        2. Target skin types and concerns
        3. Texture and formulation
        4. Price to value ratio
        5. Which one might be better for different scenarios
        
        Be objective and informative.
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error comparing products: {str(e)}"
    
    def get_routine_advice(self, skin_type: str, concerns: List[str],
                          budget: str = "mid_range") -> str:
        """
        Get complete skincare routine advice
        
        Parameters:
        skin_type (str): User's skin type
        concerns (List[str]): Skin concerns
        budget (str): Budget range
        
        Returns:
        str: Complete routine advice
        """
        prompt = f"""
        Create a complete skincare routine for someone with:
        - Skin Type: {skin_type}
        - Concerns: {', '.join(concerns)}
        - Budget: {budget}
        
        Include:
        1. Morning routine steps with product types
        2. Evening routine steps with product types
        3. Weekly treatments (if applicable)
        4. Key ingredients to look for in each step
        5. Tips for building this routine
        
        Make it practical and easy to follow.
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error getting routine advice: {str(e)}"