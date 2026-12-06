import os, sys, torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

load_dotenv()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("BAAI/bge-m3", device=device)
if device == "cuda":
    model.half()

client = QdrantClient(url=os.environ["QDRANT_CLUSTER_URL"], api_key=os.environ["QDRANT_API_KEY"])

def search(query, lang=None, k=5):
    vec = model.encode(query, normalize_embeddings=True).tolist()
    flt = Filter(must=[FieldCondition(key="language", match=MatchValue(value=lang))]) if lang else None
    return client.query_points("schemes", query=vec, query_filter=flt, limit=k, with_payload=True).points

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "documents required for fishermen relief in Puducherry"
    for p in search(q, lang="en"):
        pl = p.payload
        print(f"{p.score:.3f}  {pl['chunk_id']}  [{pl['section']}]  {pl['scheme_name'][:60]}")