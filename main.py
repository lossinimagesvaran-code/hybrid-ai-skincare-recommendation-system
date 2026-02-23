import argparse
import sys
from src.data_loader import SkincareDataLoader
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.sentiment_analyzer import SentimentAnalyzer
from src.gemini_recommender import GeminiRecommender
from src.hybrid_recommender import HybridRecommender


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Skincare Recommender System")
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'recommend', 'app'],
                       help='Mode to run: train, recommend, or app')
    parser.add_argument('--product', type=str, help='Product ID for recommendations')
    parser.add_argument('--skin-type', type=str, help='Skin type for recommendations')
    parser.add_argument('--n', type=int, default=10, help='Number of recommendations')
    
    args = parser.parse_args()
    
    if args.mode == 'app':
        # Run Streamlit app
        import subprocess
        subprocess.run(['streamlit', 'run', 'app/streamlit_app.py'])
        return
    
    # Load data
    print("="*60)
    print("Skincare Recommender System")
    print("="*60)
    
    loader = SkincareDataLoader()
    if not loader.run_pipeline():
        sys.exit(1)
    
    products = loader.products
    reviews = loader.reviews
    
    # Train content-based model
    print("\n" + "="*60)
    print("Training Models")
    print("="*60)
    
    content_based = ContentBasedRecommender()
    content_based.fit(products)
    content_based.save()
    
    # Train collaborative model
    collaborative = CollaborativeRecommender()
    collaborative.fit(reviews, products)
    collaborative.save()
    
    # Analyze sentiment
    sentiment = SentimentAnalyzer()
    reviews_with_sentiment = sentiment.analyze_reviews_batch(reviews)
    
    # Initialize Gemini
    try:
        gemini = GeminiRecommender()
        gemini.load_data(products, reviews_with_sentiment)
        print("✓ Gemini AI initialized")
    except Exception as e:
        print(f"✗ Gemini AI not available: {e}")
        gemini = None
    
    # Create hybrid recommender
    hybrid = HybridRecommender(content_based, collaborative, sentiment, gemini)
    hybrid.load_data(products, reviews_with_sentiment)
    
    if args.mode == 'recommend':
        if args.product:
            # Recommend by product
            recs = hybrid.recommend_by_product(args.product, args.n)
            print(f"\nRecommendations based on product {args.product}:")
            for i, rec in enumerate(recs, 1):
                print(f"{i}. {rec['product_name']} - {rec['brand_name']}")
                print(f"   Price: ${rec['price']:.2f}")
                if 'similarity_score' in rec:
                    print(f"   Similarity: {rec['similarity_score']:.3f}")
                print()
        
        elif args.skin_type:
            # Recommend by skin type
            recs = hybrid.recommend_by_skin_type(args.skin_type, args.n)
            print(f"\nRecommendations for {args.skin_type} skin:")
            for i, rec in enumerate(recs, 1):
                print(f"{i}. {rec['product_name']} - {rec['brand_name']}")
                print(f"   Price: ${rec['price']:.2f}")
                print(f"   Rating: {rec.get('rating', 'N/A')}")
                print()
    
    print("\n" + "="*60)
    print("✓ Done!")
    print("="*60)


if __name__ == "__main__":
    main()