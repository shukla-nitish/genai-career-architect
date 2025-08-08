from fastapi import APIRouter, HTTPException, Depends
from fastapi import UploadFile, File
from typing import Union
from bson import ObjectId
from datetime import datetime

from utils import extract_text_from_docx, extract_text_from_pdf, extract_text_from_txt

from main import get_current_user, User, ChatSession
from main import profile_collection, jd_collection, chat_collection
from main import HumanMessage
from main import jd_agent

from langchain.prompts import PromptTemplate
from agents.prompts import fetch_jd_summary_prompt

jd_router = APIRouter(prefix="/jd", tags=["Job Description Parser"])

@jd_router.post("/upload")
async def upload_file(file: Union[UploadFile, str] = File(...),
                      current_user: User = Depends(get_current_user)):
    filename = file.filename.lower()

    try:
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(file)
        elif filename.endswith(".docx"):
            text = extract_text_from_docx(file)
        elif filename.endswith(".txt"):
            text = extract_text_from_txt(file)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")
    
    # Extract Key Responsibilities, and Skills
    prompt_template = f"{fetch_jd_summary_prompt}\n\nJD:\n\"\"\"{text}\"\"\""
    result = jd_agent.invoke(prompt_template)
    result = result.model_dump()
    
    # Upload the extracted info to the db
    result["user_id"] = current_user.id
    result["filename"] = filename
    result["file_type"] = filename.split('.')[-1]
    result["uploaded_at"] = datetime.utcnow()
    result["raw_text"] = text
    jd_collection.insert_one(result)
    
    # Create a new chat associated with this jd, so we can fetch the jd whenever required
    associated_chat = ChatSession(user_id=result["user_id"], jd_id=result["_id"])
    associated_chat = associated_chat.model_dump(by_alias=True)
    associated_chat["user_id"] = ObjectId(associated_chat["user_id"])
    associated_chat["_id"] = ObjectId(associated_chat["_id"])
    associated_chat["jd_id"] = ObjectId(associated_chat["jd_id"])
    chat_collection.insert_one(associated_chat)

    # Change ObjectId to str to return
    result["user_id"] = str(result["user_id"])
    result["_id"] = str(result["_id"])
    result["chat_id"] = str(associated_chat["_id"])
    
    return result

@jd_router.post("/generate")
async def generate_resume(current_user: User = Depends(get_current_user)): 
    # Need to store the file somewhere
    
    # Fetch user profile
    profile = profile_collection.find_one({"user_id": current_user.id})
    profile.pop('_id')
    profile.pop('user_id')
    print(profile)
    
    # See if Profile is enough or not to build resume + Cover letter
    
    # If it's not then we return a message asking a question
    
    # Else return a message saying that the profile is enough and documents have been built

    return {"content": "Something"}