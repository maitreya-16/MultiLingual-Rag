import json, os, uuid
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, PayloadSchemaType

load_dotenv()  # reads QDRANT_CLUSTER_URL and QDRANT_API_KEY from .env

COLLECTION = "schemes"
FILES = [
    "chunks/chunks_en.jsonl",
    "chunks/chunks_hi.jsonl",
    "chunks/chunks_mr.jsonl",
]
BATCH = 64
PAYLOAD_KEYS = [
    "chunk_id", "parent_id", "scheme_id", "scheme_name", "state", "level",
    "section", "section_label", "language", "categories", "source_url", "body",
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
model = SentenceTransformer("BAAI/bge-m3", device=device)
if device == "cuda":
    model.half()
model.max_seq_length = 1024

client = QdrantClient(
    url=os.environ["QDRANT_CLUSTER_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    timeout=60,
)

if not client.collection_exists(COLLECTION):
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )
    client.create_payload_index(COLLECTION, "language", PayloadSchemaType.KEYWORD)

for path in FILES:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    for i in range(0, len(rows), BATCH):
        batch = rows[i : i + BATCH]
        vecs = model.encode(
            [r["text"] for r in batch],
            batch_size=16,
            normalize_embeddings=True,
        )
        client.upsert(
            COLLECTION,
            points=[
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["chunk_id"])),
                    vector=v.tolist(),
                    payload={k: r.get(k) for k in PAYLOAD_KEYS},
                )
                for r, v in zip(batch, vecs)
            ],
        )
        print(f"{path}: {min(i + BATCH, len(rows))}/{len(rows)}")

print("done:", client.count(COLLECTION).count, "points")