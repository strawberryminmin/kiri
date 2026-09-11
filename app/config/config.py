import os
from dotenv import load_dotenv

load_dotenv(override=True)

GROQ_API_KEY= os.environ.get("GROQ_API_KEY", "").strip()

DB_FAISS_PATH= "vectorstore/db_faiss"
DATA_PATH= "data/"

CHUNK_SIZE= 500
CHUNK_OVERLAP= 50