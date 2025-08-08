import os
import faiss
import numpy as np
from dotenv import load_dotenv
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi

# Load environment variables from .env file
load_dotenv()

# --- MongoDB Connection ---
MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise ValueError("MONGO_URI environment variable not set!")

client = MongoClient(MONGO_URI, server_api=ServerApi('1'))

# Send a ping to confirm a successful connection
try:
    client.admin.command('ping')
    print("Pinged your deployment. You successfully connected to MongoDB!")
except Exception as e:
    print(e)

db = client.aicareer  # We'll name our database 'aicareer'
user_collection = db.get_collection("users") # Collection for user profiles
profile_collection = db.get_collection("profiles") # For storing ResumeSchema documents
chat_collection = db.get_collection("chat_sessions") # For storing conversations
jd_collection = db.get_collection("job_descriptions") # For storing JD and their respective summaries

# --- FAISS Vector Store Initialization ---
# For simplicity, we'll manage FAISS in memory and save it to a file.
# In a production system, you'd use a more robust, managed vector DB.

# The dimension of the vectors. OpenAI's text-embedding-ada-002 uses 1536.
EMBEDDING_DIM = 1536 
FAISS_INDEX_FILE = "faiss_index.bin"

# Initialize a flat L2 index. It performs an exhaustive search.
faiss_index = faiss.IndexFlatL2(EMBEDDING_DIM)

# For now, we'll also need a way to map the index's IDs back to our data.
# This is a simple in-memory mapping.
index_to_doc_id = {}

# You could add logic here to load the index from the file if it exists
# if os.path.exists(FAISS_INDEX_FILE):
#     faiss_index = faiss.read_index(FAISS_INDEX_FILE)
#     print(f"✅ Loaded FAISS index from {FAISS_INDEX_FILE}.")
# else:
#     print("✅ Initialized new FAISS index.")

print(f"✅ FAISS index is ready with {faiss_index.ntotal} vectors.")

