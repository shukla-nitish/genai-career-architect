import os
from datetime import timedelta
from typing import Annotated, Optional

#from agents.agents import app as agent_app # Import the compiled LangGraph app

from auth import (ACCESS_TOKEN_EXPIRE_MINUTES, create_access_token,
                  decode_access_token, get_password_hash, verify_password)
from database import chat_collection, profile_collection, user_collection, jd_collection
from database import EMBEDDING_DIM
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from bson import ObjectId
from schemas.schemas import ChatMessage, ChatSession, ContactInfo, ProfileSchema, UserBase, UserCreate, UserInDB, User
from langchain_core.messages import HumanMessage, AIMessage

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from qdrant_client.http import models
from google import genai
from google.genai import types

from dotenv import load_dotenv
load_dotenv()

#--- User & Security Functions --

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]):
    """
    Dependency to get the current user from a token.
    Decodes the token, retrieves the user from the DB, and returns the user object.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    token_data = decode_access_token(token)
    if token_data is None:
        raise credentials_exception
    
    user = user_collection.find_one({"email": token_data.email})
    
    if user is None:
        raise credentials_exception

    return User(**user)

collection_name = "master_profile"
qdrant_client = QdrantClient(
    url="https://d6868f4a-47ac-468a-b306-677b8b64ee7f.europe-west3-0.gcp.cloud.qdrant.io:6333", 
    api_key=os.getenv("QDRANT_API_KEY"),
)
if not qdrant_client.collection_exists(collection_name):
   qdrant_client.create_collection(
      collection_name=collection_name,
      vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
   )
   qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="user_id",
        field_schema=models.PayloadSchemaType.KEYWORD,  # user_id is string-like
    )
   qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="file_type",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

qdrant_embedding_model = genai.Client(api_key=os.getenv("EMBEDDING_KEY"),)

def embed_text(text):
    response = qdrant_embedding_model.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)
    )
    return response.embeddings[0].values


FILES_DIR = "files"
os.makedirs(FILES_DIR, exist_ok=True)

# Build Agents and Chains
from agents.agents import jd_summary_agent, thinking_agent, interview_qna_agent
jd_agent = jd_summary_agent()
agent_app = thinking_agent()
interview_agent = interview_qna_agent()

# Initialize orchestrator after everything is initialized to avoid circular imports
# Needs to be imported before routes, because chat route makes use of this
from agents.orchestrator import make_orchestrator
orchestrator = make_orchestrator()
print("Built Orchestrator")

# Import all routes
from routes.jd_parser import jd_router
from routes.chats import chat_router
from routes.files import files_router

"""
# QDRANT TEST, DO NOT USE
from agents.vector_db import embed_project, embed_work_experience
from schemas.schemas import ProjectItem, ExperienceItem, Period

project1 = ProjectItem(title="Predicting Hard Drive Failures - Data Analytics", 
                       technologies=["Testing"],
                       period=Period(start_date="2024-04-01", end_date="2024-04-30"),
                       description=["Developed a predictive model for hard drive failure leveraging ML techniques and SMART attribute data in the Walmart Hackathon, collaborating closely with team members to identify key features and optimize model performance.",
                                    "Enhanced model accuracy by engineering features, improving reliability in identifying drive failures.",
                                    "Collaborated closely on algorithm selection, presenting project findings and the model at the Walmart Hackathon"])

experience1 = ExperienceItem(title="Research Intern",
                             company="Samsung Research Institute",
                             location="Delhi",
                             period=Period(start_date="2025-05-12",end_date="2025-07-25"),
                             responsibilities=["Built a PoC distilling a vision encoder from VLM (BLIP) with ResNet-50 for open-vocabulary classification on COCO.",
                                               "Designed a custom loss merging Affinity Mimicking Loss and MSE with trainable weights for better embedding alignment.",
                                               "Used a two-stage distillation framework—projection alignment then backbone distillation, adapted from an IISc paper."])

embed_project("6895c8867feaa6dc3d6a76a8", project1.model_dump())
embed_work_experience("6895c8867feaa6dc3d6a76a8", experience1.model_dump())
"""

# --- FastAPI App Initialization ---
app = FastAPI(title="AI Career Architect API")

# Register routes
app.include_router(jd_router)
app.include_router(chat_router)
app.include_router(files_router)

# --- API Endpoints ---

@app.post("/signup", response_model=User)
def signup_user(user_in: UserCreate):
    """Endpoint for new user registration."""
    if user_collection.find_one({"email": user_in.email}):
        raise HTTPException(status_code=400, detail="Email already registered")

    # 1. Create the user document
    hashed_password = get_password_hash(user_in.password)
    user_doc = UserInDB(email=user_in.email, full_name=user_in.full_name, hashed_password=hashed_password)
    result = user_collection.insert_one(user_doc.model_dump())
    user_id = result.inserted_id

    # 2. Create the corresponding master profile document
    contact_info = ContactInfo(name=user_in.full_name, email=user_in.email)
    profile_doc = ProfileSchema(user_id=user_id, contact_information=contact_info)
    data = profile_doc.model_dump(by_alias=True)
    data["_id"] = ObjectId(data["_id"])
    data["user_id"] = ObjectId(data["user_id"])
    profile_collection.insert_one(data)
    
    created_user = User(**user_doc.model_dump())
    return created_user

class Token(BaseModel):
    """Model for the access token response."""
    access_token: str
    token_type: str

@app.post("/login", response_model=Token)
def login_for_access_token(form_data: Annotated[OAuth2PasswordRequestForm, Depends()]):
    """
    Endpoint for user login. Verifies credentials and returns a JWT token.
    """
    user = user_collection.find_one({"email": form_data.username})
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user["email"]}, expires_delta=access_token_expires
    )
    
    return {"access_token": access_token, "token_type": "bearer"}


@app.get("/users/me", response_model=User)
async def read_users_me(current_user: Annotated[User, Depends(get_current_user)]):
    """Fetches the profile of the currently logged-in user."""
    return User(**current_user.model_dump())


# --- Conversational Endpoint ---
class IntakeRequest(BaseModel):
    text: str
    session_id: Optional[str] = None

class IntakeResponse(BaseModel):
    response: str
    session_id: str

@app.post("/profile/intake", response_model=IntakeResponse)
async def conversational_profile_intake(
    request: IntakeRequest,
    current_user: Annotated[User, Depends(get_current_user)]
):
    """
    Handles the conversational interaction for profile management.
    """
    user_id = str(current_user.id)
    new_chat = False
    # 1. Load or create the chat session
    if request.session_id and ObjectId.is_valid(request.session_id):
        session_id_obj = str(request.session_id)
        session_data = chat_collection.find_one({"_id": session_id_obj, "user_id": user_id})
        chat_session = ChatSession(**session_data) if session_data else None
    else:
        chat_session = None
        new_chat = True

    if not chat_session:
        # For a new session, we only need the user's first message.
        # The agent itself will provide the initial greeting.
        chat_session = ChatSession(user_id=user_id, messages=[])

    # 2. Add the new user message to the history
    chat_session.messages.append(ChatMessage(role="user", content=request.text))

    # 3. Run the LangGraph agent
    # We need to convert our ChatMessage objects to LangChain's BaseMessage objects
    langchain_messages = []
    for msg in chat_session.messages:
        if msg.role == "user":
            langchain_messages.append(HumanMessage(content=msg.content))
        else:
            langchain_messages.append(AIMessage(content=msg.content))

    graph_input = {
        "messages": langchain_messages,
        "user_id": str(user_id)
    }
    # The agent's state is not directly returned, so we don't need to worry about it here.
    graph_output = agent_app.invoke(graph_input)
    ai_response = graph_output["messages"][-1].content

    # 4. Save the AI's response and update the chat session in the DB
    chat_session.messages.append(ChatMessage(role="ai", content=ai_response))
    
    if not new_chat:
        chat_collection.update_one(
            {"_id": session_id_obj},
            {"$set": {"messages": [msg.model_dump() for msg in chat_session.messages]}}
        )
    else:
        result = chat_collection.insert_one(chat_session.model_dump(by_alias=True))
        session_id_obj = result.inserted_id

    return IntakeResponse(response=ai_response, session_id=str(session_id_obj))

def sanitize_job_description(jd: str) -> str:
    """Replace actual newlines with escaped newlines for safe JSON handling."""
    return jd.replace('\r\n', '\\n').replace('\n', '\\n')

class InterviewQnARequest(BaseModel):
    job_description: str

class InterviewQnAResponse(BaseModel):
    final_qna_script: dict

@app.post("/interview/qna", response_model=InterviewQnAResponse)
def generate_interview_qna(request: InterviewQnARequest):
    """
    Endpoint to generate interview Q&A script from a job description using the interview_qna_agent.
    Automatically sanitizes the job description for formatting issues.
    """
    sanitized_jd = sanitize_job_description(request.job_description)
    inputs = {"job_description": sanitized_jd}
    final_state = interview_agent.invoke(inputs)
    final_script = final_state.get('final_qna_script', {})
    return InterviewQnAResponse(final_qna_script=final_script)

