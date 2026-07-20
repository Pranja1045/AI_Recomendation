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

df = pd.read_csv(os.path.join(BASE_DIR,"styles.csv"),on_bad_lines="skip")

unique_catalog = pd.read_csv(os.path.join(BASE_DIR,"unique_product_catalog.csv"))

embeddings = np.load(os.path.join(BASE_DIR,
    "image_embeddings.npy")
)

index = faiss.read_index(os.path.join(BASE_DIR,
    "faiss_index.bin")
)

image_folder = os.path.join(BASE_DIR, "images")
valid_indices = np.load(
    os.path.join(BASE_DIR,"valid_indices.npy")
).tolist()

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

    return Image.open(path)

def search_products(keyword):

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

        row = df.iloc[valid_indices[idx]]

        final_score = float(score)

        # Simple reranking
        if "shirt" in query_lower and row["articleType"] == "Shirts":
            final_score += 0.08

        if "blue" in query_lower and row["baseColour"] == "Blue":
            final_score += 0.05

        if "casual" in query_lower and row["usage"] == "Casual":
            final_score += 0.03

        results.append({
            "id": row["id"],
            "productDisplayName": row["productDisplayName"],
            "articleType": row["articleType"],
            "baseColour": row["baseColour"],
            "gender": row["gender"],
            "usage": row["usage"],
            "score": final_score
        })

    # Sort by reranked score
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return pd.DataFrame(results[:final_k])

def get_similar_products(product_id, top_k=100):

    # Find index in dataframe
    df_index = df[df["id"] == product_id].index[0]

    # Corresponding embedding index
    emb_idx = valid_indices.index(df_index)

    query_embedding = embeddings[emb_idx].reshape(1, -1).astype("float32")

    scores, indices = index.search(query_embedding, top_k)

    return scores[0], indices[0]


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

    query = df[df["id"] == product_id].iloc[0]

    allowed_types = compatibility.get(query["articleType"], [])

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
                "id": best_product["id"],
                "productDisplayName": best_product["productDisplayName"],
                "articleType": best_product["articleType"],
                "baseColour": best_product["baseColour"],
                "gender": best_product["gender"],
                "usage": best_product["usage"],
                "score": best_score
            })

    recommendations = pd.DataFrame(recommendations)

    if not recommendations.empty:
        recommendations = recommendations.sort_values(
            "score",
            ascending=False
        )

    return query, recommendations