from fastapi import APIRouter, HTTPException, Depends, status
from pydantic import BaseModel
from bson import ObjectId

from schemas.schemas import ChatMessage, ChatSession, User

from main import get_current_user
from main import orchestrator

from db_utils import fetch_all_chats, insert_chat, push_messages, rename_chat

chat_router = APIRouter(prefix="/chats", tags=["Chat Session Manager"])

class GenericRequest(BaseModel):
    id: str
    message: str

class AgentRequest(BaseModel):
    id: str
    message: str
    agent_type: str

@chat_router.get("/")
async def fetch_chats(current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    all_chats = fetch_all_chats(user_id)
    return all_chats

@chat_router.get("/create")
async def create_chat(current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    conversation = ChatSession(user_id=user_id, messages=[])
    chat_id = insert_chat(conversation) # Insert into the db
    return {"session_id": str(chat_id)}

@chat_router.post("/message")
async def respond_to_message(request: AgentRequest,
                            current_user: User = Depends(get_current_user)):
    chat_id = request.id
    message = request.message
    agent_type = request.agent_type
    user_id = ObjectId(current_user.id)
    chat_id = ObjectId(chat_id)
    # Call the agent and get response
    ai_response, response = orchestrator({"user_id": user_id, "chat_id": chat_id, "message": message, "agent_type": agent_type})
    agent_response = str(ai_response) # Some agent, take the JD content as system prompt, somehow
    # Push these messages to the db
    user_msg = ChatMessage(role="user", content=message)
    agent_response = ChatMessage(role="ai", content=agent_response)
    push_messages(user_id, chat_id, [user_msg.model_dump(), agent_response.model_dump()])
    # Return the AI's response
    return {"response": response, "session_id": str(chat_id)}

@chat_router.post("/rename")
async def rename_conversation(request: GenericRequest,
                            current_user: User = Depends(get_current_user)):
    chat_id = request.id
    new_name = request.message
    user_id = ObjectId(current_user.id)
    valid = ObjectId.is_valid(chat_id)
    if not valid:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Request chat not found",
        )
    # Try to rename the chat
    chat_id = ObjectId(chat_id)
    success = rename_chat(user_id, chat_id, new_name)
    # If failed, raise an error
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update the name",
        )
    return {"status": "Success", "session_id": str(chat_id)}