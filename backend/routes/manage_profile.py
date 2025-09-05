# app_profiles.py
from datetime import datetime
from typing import List, Optional, Dict, Annotated, Any

from bson import ObjectId
from fastapi import APIRouter, FastAPI, HTTPException, Path, Depends, status
from pydantic import BaseModel, Field, EmailStr, HttpUrl
from main import get_current_user
# Reuse existing collections and schema models
from database import chat_collection, profile_collection
from schemas.schemas import (
    User,
    ProfileSchema,
    EducationItem, ExperienceItem, ProjectItem,
    ContactInfo,
    ChatSession, ChatMessage
)

from agents.agents import profile_agent
profile_agent = profile_agent() 

profile_router = APIRouter(prefix="/profile", tags=["Profile Manager"])

# -------- Helpers --------

def serialize_profile(doc: dict) -> dict:
    """
    Parse Mongo document into ProfileSchema to ensure correct types and
    serialize with aliases (e.g., _id) and ObjectId->str encoder.
    """
    return ProfileSchema(**doc).model_dump(by_alias=True)

# -------- Request models for partial updates --------

class ContactInfoUpdate(BaseModel):
    name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[EmailStr] = None
    linkedin: Optional[HttpUrl] = None
    github: Optional[HttpUrl] = None

class SummaryUpdate(BaseModel):
    summary: Optional[str] = None

class PeriodUpdate(BaseModel):
    start_date: Optional[str] = None
    end_date: Optional[str] = None

class EducationItemUpdate(BaseModel):
    institution: Optional[str] = None
    location: Optional[str] = None
    degree: Optional[str] = None
    details: Optional[str] = None
    period: Optional[PeriodUpdate] = None

class ExperienceItemUpdate(BaseModel):
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    period: Optional[PeriodUpdate] = None
    responsibilities: Optional[List[str]] = None  # full replace for simplicity

class ProjectItemUpdate(BaseModel):
    title: Optional[str] = None
    technologies: Optional[List[str]] = None
    period: Optional[PeriodUpdate] = None
    description: Optional[List[str]] = None  # full replace for simplicity

class SkillItems(BaseModel):
    items: List[str] = Field(..., min_items=1)


# -------- Add new items --------

@profile_router.post("/education", response_model=dict, status_code=201)
def add_education(item: EducationItem,
                  current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$push": {"education": item.model_dump()}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Profile not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

@profile_router.post("/experience", response_model=dict, status_code=201)
def add_experience(item: ExperienceItem,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$push": {"experience": item.model_dump()}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Profile not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

@profile_router.post("/projects", response_model=dict, status_code=201)
def add_project(item: ProjectItem,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$push": {"projects": item.model_dump()}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Profile not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

class AchievementRequest(BaseModel):
    text: str

@profile_router.post("/achievements", response_model=dict, status_code=201)
def add_achievement(req: AchievementRequest,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$push": {"achievements": req.text}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Profile not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

@profile_router.post("/skills/{category}", response_model=dict, status_code=201)
def add_skills(category: str, payload: SkillItems,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    # Add without duplicates; use $addToSet/$each
    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$addToSet": {f"technical_skills.{category}": {"$each": payload.items}}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Profile not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

# -------- Update existing items by uid --------

def _apply_period_update(prefix: str, period: Optional[PeriodUpdate], update_doc: Dict[str, object]):
    if period is None:
        return
    if period.start_date is not None:
        update_doc[f"{prefix}.period.start_date"] = period.start_date
    if period.end_date is not None:
        update_doc[f"{prefix}.period.end_date"] = period.end_date

@profile_router.patch("/education/{uid}", response_model=dict)
def update_education(uid: str, patch: EducationItemUpdate,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    prefix = "education.$[e]"
    update_doc: Dict[str, object] = {}
    if patch.institution is not None:
        update_doc[f"{prefix}.institution"] = patch.institution
    if patch.location is not None:
        update_doc[f"{prefix}.location"] = patch.location
    if patch.degree is not None:
        update_doc[f"{prefix}.degree"] = patch.degree
    if patch.details is not None:
        update_doc[f"{prefix}.details"] = patch.details
    _apply_period_update(prefix, patch.period, update_doc)
    update_doc[f"{prefix}.updated_at"] = datetime.utcnow()

    if not update_doc:
        raise HTTPException(status_code=400, detail="No fields to update")

    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$set": update_doc},
        array_filters=[{"e.uid": uid}],
    )
    if res.matched_count == 0 or res.modified_count == 0:
        raise HTTPException(status_code=404, detail="Education item not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

@profile_router.patch("/experience/{uid}", response_model=dict)
def update_experience(uid: str, patch: ExperienceItemUpdate,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    prefix = "experience.$[x]"
    update_doc: Dict[str, object] = {}
    if patch.title is not None:
        update_doc[f"{prefix}.title"] = patch.title
    if patch.company is not None:
        update_doc[f"{prefix}.company"] = patch.company
    if patch.location is not None:
        update_doc[f"{prefix}.location"] = patch.location
    if patch.responsibilities is not None:
        update_doc[f"{prefix}.responsibilities"] = patch.responsibilities
    _apply_period_update(prefix, patch.period, update_doc)
    update_doc[f"{prefix}.updated_at"] = datetime.utcnow()

    if not update_doc:
        raise HTTPException(status_code=400, detail="No fields to update")

    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$set": update_doc},
        array_filters=[{"x.uid": uid}],
    )
    if res.matched_count == 0 or res.modified_count == 0:
        raise HTTPException(status_code=404, detail="Experience item not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

@profile_router.patch("/projects/{uid}", response_model=dict)
def update_project(uid: str, patch: ProjectItemUpdate,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    prefix = "projects.$[p]"
    update_doc: Dict[str, object] = {}
    if patch.title is not None:
        update_doc[f"{prefix}.title"] = patch.title
    if patch.technologies is not None:
        update_doc[f"{prefix}.technologies"] = patch.technologies
    if patch.description is not None:
        update_doc[f"{prefix}.description"] = patch.description
    _apply_period_update(prefix, patch.period, update_doc)
    update_doc[f"{prefix}.updated_at"] = datetime.utcnow()

    if not update_doc:
        raise HTTPException(status_code=400, detail="No fields to update")

    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$set": update_doc},
        array_filters=[{"p.uid": uid}],
    )
    if res.matched_count == 0 or res.modified_count == 0:
        raise HTTPException(status_code=404, detail="Project item not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

# -------- Contact Info, summary, Skills replace/update --------
@profile_router.patch("/contact-information", response_model=dict)
def patch_contact_information(patch: ContactInfoUpdate,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    # Build $set only for provided fields
    update = {}
    if patch.name is not None:
        update["contact_information.name"] = patch.name
    if patch.phone is not None:
        update["contact_information.phone"] = patch.phone
    if patch.email is not None:
        update["contact_information.email"] = str(patch.email)
    if patch.linkedin is not None:
        update["contact_information.linkedin"] = str(patch.linkedin)
    if patch.github is not None:
        update["contact_information.github"] = str(patch.github)

    if not update:
        raise HTTPException(status_code=400, detail="No fields to update")

    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$set": update},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Profile not found")

    doc = profile_collection.find_one({"user_id": user_id}, {"contact_information": 1, "_id": 0})
    return {"contact_information": ContactInfo(**doc.get("contact_information", {})).model_dump()}

@profile_router.patch("/summary", response_model=dict)
def patch_summary(patch: SummaryUpdate,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    update = {}
    if patch.summary is not None:
        update["summary"] = patch.summary

    if not update:
        raise HTTPException(status_code=400, detail="No fields to update")

    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$set": update},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Profile not found")

    doc = profile_collection.find_one({"user_id": user_id}, {"summary": 1, "_id": 0})
    return {"summary": doc.get("summary", "")}

@profile_router.patch("/skills/{category}", response_model=dict)
def replace_skill_category(category: str, payload: SkillItems,
                   current_user: User = Depends(get_current_user)):
    user_id = ObjectId(current_user.id)
    res = profile_collection.update_one(
        {"user_id": user_id},
        {"$set": {f"technical_skills.{category}": payload.items}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Profile not found")
    doc = profile_collection.find_one({"user_id": user_id})
    return serialize_profile(doc)

# ------------------------ Conversational AI Profile Manager Endpoint ------------------------
class IntakeRequest(BaseModel):
    text: str
    session_id: Optional[str] = None

class IntakeResponse(BaseModel):
    response: str
    session_id: str


@profile_router.post("/intake", response_model=IntakeResponse)
async def conversational_profile_manager(
    request: IntakeRequest,
    current_user: Annotated[User, Depends(get_current_user)]
):
    """
    Handles the conversational interaction for profile management.
    """
    user_id = str(current_user.id)

    # 1. Load or create the chat session
    if request.session_id and ObjectId.is_valid(request.session_id):
        session_id_obj = ObjectId(request.session_id)
        session_data = chat_collection.find_one({"_id": session_id_obj, "user_id": ObjectId(user_id)})
        chat_session = ChatSession(**session_data) if session_data else None
        print("\n\nLoaded existing chat session:\n", chat_session)
    else:
        chat_session = None
        new_chat = True

    if not chat_session:
        chat_session = ChatSession(user_id=user_id, messages=[])
        data = chat_session.model_dump(by_alias=True)
        data["_id"] = ObjectId(data["_id"])
        data["user_id"] = ObjectId(data["user_id"])
        insert_res = chat_collection.insert_one(data)
        session_id_obj = insert_res.inserted_id

    # 2. Add the new user message to the history
    chat_session.messages.append(ChatMessage(role="user", content=request.text))
    chat_collection.update_one(
        {"_id": session_id_obj},
        {"$set": {"messages": [m.model_dump() for m in chat_session.messages]}}
    )
    # 3) Build graph input by directly injecting full prior history
    history_as_dicts: List[Dict[str, Any]] = [
        {"role": m.role, "content": m.content} for m in chat_session.messages
    ]
    graph_input = {"messages": history_as_dicts, "user_id": str(user_id)}

    print("\n\ninside endpoint: graph input:\n", graph_input)
    try:
        result = profile_agent.invoke(graph_input)
    except Exception as e:
        raise e

    ai_response = None
    msgs = result.get("messages")
    if msgs:
        for m in reversed(msgs):
            if hasattr(m, "content"):
                ai_response = m.content
                break
    if not ai_response:
        ai_response = "I'm sorry, I couldn't process your request. Please try again later."
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate AI response"
        )
    # 4. Save the AI's response and update the chat session in the DB
    chat_session.messages.append(ChatMessage(role="ai", content=ai_response))
    chat_collection.update_one(
        {"_id": session_id_obj},
        {"$set": {"messages": [m.model_dump() for m in chat_session.messages]}}
    )
    
    return IntakeResponse(response=ai_response, session_id=str(session_id_obj))