from fastapi import APIRouter, HTTPException, Depends, status
from pydantic import BaseModel
from bson import ObjectId

from schemas.schemas import ChatMessage, ChatSession, User
from langchain_core.messages import HumanMessage

from main import get_current_user

from db_utils import fetch_all_chats, fetch_conversation, insert_chat, push_messages, rename_chat
from db_utils import fetch_jd

chat_router = APIRouter(prefix="/chats", tags=["Chat Session Manager"])

class GenericRequest(BaseModel):
    id: str
    some_string: str

@chat_router.get("/")
async def fetch_chats(current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    all_chats = fetch_all_chats(user_id)
    return all_chats

@chat_router.post("/message")
async def create_or_respond(request: GenericRequest,
                            current_user: User = Depends(get_current_user)):
    chat_id = request.id
    message = request.some_string
    user_id = ObjectId(current_user.id)
    valid = ObjectId.is_valid(chat_id)
    found, jd_available = False, False
    if valid:
        # Try to fetch the chat
        chat_id = ObjectId(chat_id)
        found, conversation, jd_available, jd_id = fetch_conversation(user_id=user_id, chat_id=chat_id)
    # If not found, then create a new session
    if not found: 
        conversation = ChatSession(user_id=user_id, messages=[])
        chat_id = insert_chat(conversation) # Insert into the db
        conversation = conversation.messages
    # If JD is available, then fetch its summary, key responsibilities, skills
    if jd_available:
        jd = fetch_jd(user_id, jd_id)
        summary, key_resp, skills = jd["summary"], jd["key_responsibilities"], jd["required_skills"]
    # Add User message to the conversation
    conversation.append(HumanMessage(content=message))
    # Call the agent and get response
    # ##################################################################################
    agent_response = "Some Response" # Some agent, take the JD content as system prompt, somehow
    # Push these messages to the db
    user_msg = ChatMessage(role="user", content=message)
    agent_response = ChatMessage(role="ai", content=agent_response)
    push_messages(user_id, chat_id, [user_msg.model_dump(), agent_response.model_dump()])
    # Return the AI's response
    return {"response": agent_response.content, "session_id": str(chat_id)}

@chat_router.post("/rename")
async def rename_conversation(request: GenericRequest,
                            current_user: User = Depends(get_current_user)):
    chat_id = request.id
    new_name = request.some_string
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