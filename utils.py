import os
import faiss
import torch
import numpy as np
import pandas as pd

from PIL import Image

from transformers import CLIPModel, CLIPProcessor


device = "cuda" if torch.cuda.is_available() else "cpu"

model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(device)

processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

BASE_DIR = os.path.dirname(__file__)

try:
    df = pd.read_csv(os.path.join(BASE_DIR,"styles.csv"),on_bad_lines="skip")
except Exception as e:
    print(f"Error loading styles.csv: {e}")
    df = pd.DataFrame()

try:
    unique_catalog = pd.read_csv(os.path.join(BASE_DIR,"unique_product_catalog.csv"))
except Exception as e:
    print(f"Error loading unique_product_catalog.csv: {e}")
    unique_catalog = pd.DataFrame()

try:
    embeddings = np.load(os.path.join(BASE_DIR,
        "image_embeddings.npy")
    )
except Exception as e:
    print(f"Error loading image_embeddings.npy: {e}")
    embeddings = np.array([])

try:
    index = faiss.read_index(os.path.join(BASE_DIR,
        "faiss_index.bin")
    )
except Exception as e:
    print(f"Error loading faiss_index.bin: {e}")
    index = None

image_folder = os.path.join(BASE_DIR, "images")

try:
    valid_indices = np.load(
        os.path.join(BASE_DIR,"valid_indices.npy")
    ).tolist()
except Exception as e:
    print(f"Error loading valid_indices.npy: {e}")
    valid_indices = []

compatibility = {
    "Shirts": ["Jeans", "Casual Shoes", "Watches", "Belts"],
    "T-shirts": ["Jeans", "Sneakers", "Caps", "Watches"],
    "Jeans": ["Shirts", "Casual Shoes", "Belts"],
    "Formal Shoes": ["Formal Shirts", "Trousers", "Belts", "Watches"],
    "Casual Shoes": ["Jeans", "T-shirts"],
    "Track Pants": ["Sports Shoes", "T-shirts"],
    "Sunglasses": ["T-shirts", "Watches"],
    "Watches": ["Shirts", "Shoes","Sunglasses"],
    "Handbags": ["Heels", "Dresses"]
}

def load_image(product_id):

    path = os.path.join(
        image_folder,
        f"{product_id}.jpg"
    )

    try:
        if not os.path.exists(path):
            return Image.new("RGB", (224, 224), color=(220, 220, 220))
        return Image.open(path)
    except Exception as e:
        print(f"Error loading image {product_id} at {path}: {e}")
        return Image.new("RGB", (224, 224), color=(220, 220, 220))

def search_products(keyword):

    try:
        if df.empty or "productDisplayName" not in df.columns:
            return pd.DataFrame(columns=["id", "productDisplayName"])
        return df[
            df["productDisplayName"]
            .str.contains(
                keyword,
                case=False,
                na=False
            )
        ][
            ["id","productDisplayName"]
        ]
    except Exception as e:
        print(f"Error in search_products: {e}")
        return pd.DataFrame(columns=["id", "productDisplayName"])

def reverse_search(query, top_k=50, final_k=5):
    """
    Perform reverse product search using a text query.

    Parameters:
        query (str): Text description of the product.
        top_k (int): Number of nearest neighbors retrieved from FAISS.
        final_k (int): Number of products returned after reranking.

    Returns:
        pd.DataFrame: Top matching products with similarity scores.
    """
    try:
        if index is None or df.empty:
            print("Cannot run reverse_search: index or df is missing/empty.")
            return pd.DataFrame()

        # Generate text embedding
        inputs = processor(text=[query], return_tensors="pt").to(device)

        with torch.no_grad():
            text_embedding = model.get_text_features(**inputs)
        
        # Normalize embedding
        text_embedding = text_embedding / text_embedding.norm(dim=-1, keepdim=True)
        print("Model type:", type(model))
        print("Embedding type:", type(text_embedding))
            
        # Search FAISS
        scores, indices = index.search(
            text_embedding.cpu().numpy().astype("float32"),
            top_k
        )

        results = []

        query_lower = query.lower()

        for score, idx in zip(scores[0], indices[0]):
            if idx >= len(valid_indices) or idx < 0:
                continue
            df_idx = valid_indices[idx]
            if df_idx >= len(df) or df_idx < 0:
                continue
            row = df.iloc[df_idx]

            final_score = float(score)

            # Simple reranking
            if "shirt" in query_lower and row.get("articleType") == "Shirts":
                final_score += 0.08

            if "blue" in query_lower and row.get("baseColour") == "Blue":
                final_score += 0.05

            if "casual" in query_lower and row.get("usage") == "Casual":
                final_score += 0.03

            results.append({
                "id": row.get("id"),
                "productDisplayName": row.get("productDisplayName"),
                "articleType": row.get("articleType"),
                "baseColour": row.get("baseColour"),
                "gender": row.get("gender"),
                "usage": row.get("usage"),
                "score": final_score
            })

        # Sort by reranked score
        results = sorted(results, key=lambda x: x["score"], reverse=True)

        return pd.DataFrame(results[:final_k])
    except Exception as e:
        print(f"Error in reverse_search: {e}")
        return pd.DataFrame()

def get_similar_products(product_id, top_k=100):
    try:
        if df.empty or index is None or len(embeddings) == 0:
            return np.array([]), np.array([])

        # Find index in dataframe
        matches = df[df["id"] == product_id].index
        if len(matches) == 0:
            return np.array([]), np.array([])
        df_index = matches[0]

        # Corresponding embedding index
        if df_index not in valid_indices:
            return np.array([]), np.array([])
        emb_idx = valid_indices.index(df_index)

        if emb_idx >= len(embeddings):
            return np.array([]), np.array([])

        query_embedding = embeddings[emb_idx].reshape(1, -1).astype("float32")

        scores, indices = index.search(query_embedding, top_k)

        return scores[0], indices[0]
    except Exception as e:
        print(f"Error in get_similar_products: {e}")
        return np.array([]), np.array([])


def recommendation_score(query, candidate):

    score = 0

    # Same gender
    if query["gender"] == candidate["gender"]:
        score += 3

    # Same usage
    if query["usage"] == candidate["usage"]:
        score += 2

    # Same master category
    if query["masterCategory"] == candidate["masterCategory"]:
        score += 1

    # Different article type (important!)
    if query["articleType"] != candidate["articleType"]:
        score += 4

    # Different subcategory
    if query["subCategory"] != candidate["subCategory"]:
        score += 2

    if query["season"] == candidate["season"]:
        score += 1

    if query["baseColour"] == candidate["baseColour"]:
        score += 1

    if query["year"] == candidate["year"]:
        score += 1

    return score

def metadata_score(query, candidate):

    score = 0

    if query["gender"] == candidate["gender"]:
        score += 4

    if query["usage"] == candidate["usage"]:
        score += 3

    if query["season"] == candidate["season"]:
        score += 1

    if query["baseColour"] == candidate["baseColour"]:
        score += 2
    

    return score

def recommend_products(product_id):
    try:
        if df.empty:
            return pd.Series(), pd.DataFrame()

        matches = df[df["id"] == product_id]
        if matches.empty:
            return pd.Series(), pd.DataFrame()
        query = matches.iloc[0]

        allowed_types = compatibility.get(query.get("articleType"), [])

        recommendations = []

        for article_type in allowed_types:

            # All products of this compatible type
            candidates = df[df["articleType"] == article_type]

            best_score = -1
            best_product = None

            for _, row in candidates.iterrows():

                score = recommendation_score(query, row)

                if score > best_score:
                    best_score = score
                    best_product = row

            if best_product is not None:

                recommendations.append({
                    "id": best_product.get("id"),
                    "productDisplayName": best_product.get("productDisplayName"),
                    "articleType": best_product.get("articleType"),
                    "baseColour": best_product.get("baseColour"),
                    "gender": best_product.get("gender"),
                    "usage": best_product.get("usage"),
                    "score": best_score
                })

        recommendations = pd.DataFrame(recommendations)

        if not recommendations.empty:
            recommendations = recommendations.sort_values(
                "score",
                ascending=False
            )

        return query, recommendations
    except Exception as e:
        print(f"Error in recommend_products: {e}")
        return pd.Series(), pd.DataFrame()