from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"   
)

def embed_texts(texts, batch_size=48):
    return model.encode(
        texts,
        batch_size=batch_size,          
        normalize_embeddings=True,
        show_progress_bar=True
    ).tolist()


def embed_query(query):
    return model.encode(
        [query],
        normalize_embeddings=True
    )[0].tolist()