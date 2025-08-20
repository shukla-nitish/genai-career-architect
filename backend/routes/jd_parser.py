from fastapi import APIRouter, HTTPException, Depends, status
from fastapi import UploadFile, File, Form
from typing import Union
from bson import ObjectId
from datetime import datetime
from bson import ObjectId
from schemas.schemas import ChatSession, User

from utils import extract_text_from_docx, extract_text_from_pdf, extract_text_from_txt
from db_utils import insert_jd
from db_utils import insert_chat

from main import get_current_user
from main import jd_agent

from agents.prompts import fetch_jd_summary_prompt

jd_router = APIRouter(prefix="/jd", tags=["Job Description Parser"])

@jd_router.post("/upload")
async def upload_file(file: Union[UploadFile, str] = File(...),
                      current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    filename = file.filename.lower()

    try:
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(file)
        elif filename.endswith(".docx"):
            text = extract_text_from_docx(file)
        elif filename.endswith(".txt"):
            text = extract_text_from_txt(file)
        else:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported file type")
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Error processing file: {str(e)}")
    
    # Extract Key Responsibilities, and Skills
    prompt_template = f"{fetch_jd_summary_prompt}\n\nJD:\n\"\"\"{text}\"\"\""
    result = jd_agent.invoke(prompt_template)
    result = result.model_dump()
    
    # Create a new chat
    conversation = ChatSession(user_id=user_id, messages=[])
    chat_id = insert_chat(conversation)
    
    # Upload the extracted info to the db, and add jd id to the chat
    result["user_id"] = current_user.id
    result["filename"] = filename
    result["file_type"] = filename.split('.')[-1]
    result["uploaded_at"] = datetime.utcnow()
    result["raw_text"] = text
    chat_id = ObjectId(chat_id)
    jd_id = insert_jd(current_user.id, chat_id, result)

    # Change ObjectId to str to return
    result["user_id"] = str(current_user.id)
    result["_id"] = str(jd_id)
    result["chat_id"] = str(chat_id)
    
    return result