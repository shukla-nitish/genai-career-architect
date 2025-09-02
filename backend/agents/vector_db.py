import hashlib
import os
from main import collection_name, qdrant_client, embed_text
from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue
from langchain_community.document_loaders import TextLoader
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import Qdrant
from qdrant_client import QdrantClient


def embed_work_experience(user_id, work_experience):
    text = f"Title: {work_experience['title']}\nCompany: {work_experience['company']}\nResponsibilities: {', '.join(work_experience['responsibilities'])}"
    
    vector = embed_text(text)

    qdrant_client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % (10**12),
                vector=vector,
                payload={"user_id": str(user_id), "file_type": "work_experience", "value": work_experience}
            )
        ]
    )

def embed_project(user_id, project):
    print("DUMPINNG PROJECT")
    text = f"Title: {project['title']}\nTechnologies: {project['technologies']}\nDescription: {', '.join(project['description'])}"
    
    vector = embed_text(text)

    qdrant_client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % (10**12),
                vector=vector,
                payload={"user_id": str(user_id), "file_type": "project", "value": project}
            )
        ]
    )

def top_k_search(user_id, query, file_type, top_k):
    query_vector = embed_text(query)
    print("===================================== PERFORMING TOP-K SEARCH ===============================")
    try:
        search_result = qdrant_client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key='user_id',
                        match=MatchValue(value=str(user_id))
                    ),
                    FieldCondition(
                        key='file_type',
                        match=MatchValue(value=file_type)
                    )
                ]
            )
        )
    except:
        # Failed because there were no elements in the db with corresponding filters
        print("===================================== TOP K-SEARCH FAILURE ===============================")
        print(f"Could not find any elements with filters: user_id={user_id}, file_type={file_type}")
        return []

    result = [r.payload for r in search_result]
    return result


# --- 1. Load Configuration and Define Constants ---

# Qdrant Cloud Credentials and Configuration
QDRANT_URL = os.getenv("QDRANT_CLOUD_URL_V2")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY_V2")
QDRANT_COLLECTION_NAME = "interview_coach_memory_v2" # Using a new name for a clean start

# Embedding Model Configuration
# Using FastEmbed for efficient, local, high-quality embeddings.
# The default model is "BAAI/bge-small-en-v1.5".
EMBED_MODEL = FastEmbedEmbeddings()
VECTOR_DIMENSION = 384  # Dimension for the default FastEmbed model
VECTOR_NAME = "interview_content_vector"

class VectorStoreManager:
    """
    Manages the connection and operations with a Qdrant Cloud vector store.

    This class follows the Singleton pattern to ensure only one instance
    manages the connection throughout the application's lifecycle. It is built
    following the latest documentation for qdrant-client and langchain-qdrant.
    """
    _instance = None

    def __new__(cls):
        """Creates a new instance if one doesn't exist."""
        if cls._instance is None:
            cls._instance = super(VectorStoreManager, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        """
        Initializes the Qdrant client, the LangChain Qdrant object,
        and the retriever, ensuring the collection exists.
        """
        print("--- Initializing Vector Store Manager ---")

        if not QDRANT_URL or not QDRANT_API_KEY:
            raise ValueError("QDRANT_CLOUD_URL and QDRANT_API_KEY must be set in your .env file.")

        # Initialize the raw Qdrant client for direct API interaction
        self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

        # Check for and create the collection if it doesn't exist
        self._ensure_collection_exists()

        # Initialize the LangChain Qdrant vector store object
        # This object acts as a wrapper around the client for seamless integration.
        self.db = Qdrant(
            client=self.client,
            collection_name=QDRANT_COLLECTION_NAME,
            embeddings=EMBED_MODEL,
            vector_name=VECTOR_NAME, # Specify the named vector to use
        )

        # Initialize the retriever for semantic search
        self.retriever = self.db.as_retriever(search_kwargs={"k": 5})

        # Initialize a text splitter for document chunking
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

        print("--- Vector Store Manager Initialized Successfully ---")

    def _ensure_collection_exists(self):
        """
        Checks if the configured Qdrant collection exists and creates it
        with the correct configuration if it does not.
        """            
        if self.client.collection_exists(collection_name=QDRANT_COLLECTION_NAME) == False :
          print(f"Collection '{QDRANT_COLLECTION_NAME}' not found. Creating now...")
          self.client.create_collection(
              collection_name=QDRANT_COLLECTION_NAME,
              vectors_config={
                  VECTOR_NAME: qdrant_client.models.VectorParams(
                      size=VECTOR_DIMENSION,
                      distance=qdrant_client.models.Distance.COSINE,
                  )
              },
          )
          print("Collection created successfully.")
        else :
            print("Collection Already Exists.")

    def add_text(self, text: str, metadata: dict = None):
        """
        Splits text into chunks, embeds them, and adds them to the vector store.

        Args:
            text (str): The text content to add.
            metadata (dict, optional): A dictionary of metadata to associate
                                       with the text. Defaults to None.
        """
        documents = self.text_splitter.split_documents([Document(page_content=text, metadata=metadata or {})])
        if documents:
            self.db.add_documents(documents)
            print(f"Added {len(documents)} document chunk(s) to Qdrant.")

    def retrieve(self, query: str) -> list[Document]:
        """
        Performs a semantic search for a given query and returns relevant documents.

        Args:
            query (str): The search query.

        Returns:
            list[Document]: A list of relevant documents found.
        """
        print(f"Retrieving documents for query: '{query}'")
        return self.retriever.invoke(query)
    


# Initialize the single instance of our vector store manager
vector_store_manager = VectorStoreManager()