import hashlib

from main import collection_name, qdrant_client, embed_text
from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue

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