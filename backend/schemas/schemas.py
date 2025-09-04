from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, EmailStr, HttpUrl, model_validator, field_validator
from bson import ObjectId
from pydantic_core import core_schema
from pydantic import GetCoreSchemaHandler
from pydantic_core.core_schema import CoreSchema
from uuid import uuid4

class PyObjectId(ObjectId):
    """
    Custom Pydantic type for MongoDB's ObjectId.
    """
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """
        Return a Pydantic CoreSchema that validates and serializes ObjectIds.
        """
        return core_schema.json_or_python_schema(
            json_schema=core_schema.str_schema(),
            python_schema=core_schema.with_info_plain_validator_function(cls.validate),
            serialization=core_schema.plain_serializer_function_ser_schema(str),
        )

    @classmethod
    def validate(cls, v, *args, **kwargs):
        """Validate that the input is a valid ObjectId."""
        if not ObjectId.is_valid(v):
            raise ValueError("Invalid ObjectId")
        return ObjectId(v)


# --- Resume Schema ---
class Period(BaseModel):
    """
    Represents a period of time with a start and an optional end date.
    Uses string types for dates to ensure API compatibility with models like Gemini.
    """
    start_date: str = Field(..., description="The start date of the period in 'YYYY-MM-DD' format.")
    end_date: Optional[str] = Field(None, description="The end date of the period in 'YYYY-MM-DD' format. Null if ongoing.")

    @field_validator('start_date', 'end_date')
    @classmethod
    def validate_date_format(cls, v):
        if v is None:
            return v
        try:
            datetime.strptime(v, '%Y-%m-%d')
        except ValueError:
            raise ValueError("Incorrect date format, should be YYYY-MM-DD")
        return v

    @model_validator(mode="after")
    def check_dates(self):
        if self.start_date and self.end_date:
            start_date = datetime.strptime(self.start_date, '%Y-%m-%d').date()
            end_date = datetime.strptime(self.end_date, '%Y-%m-%d').date()
            if end_date < start_date:
                raise ValueError("end_date cannot be before start_date")
        return self
    

class Metadata(BaseModel):
    """Metadata about the resume document itself."""
    version: str = "1.0"
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    target_role: Optional[str] = None
    language: str = "en-US"

'''
This does not work.
class Summary(BaseModel):
    """Wrapper for the professional summary text."""
    text: str = ''

class Achievements(BaseModel):
    """Wrapper for the list of achievements."""
    items: List[str] = []
'''

def _uid() -> str:
    return str(uuid4())

class EducationItem(BaseModel):
    uid: str = Field(default_factory=_uid, description="Stable identifier for targeted updates.")
    institution: str = Field(..., description="Name of the educational institution.")
    location: str = Field(..., description="Location of the institution.")
    degree: str = Field(..., description="The degree or program pursued.")
    details: Optional[str] = Field(None, description="Academic result (e.g., CGPA, percentage).")
    period: Period
    updated_at: datetime = Field(default_factory=datetime.utcnow)

class ExperienceItem(BaseModel):
    uid: str = Field(default_factory=_uid, description="Stable identifier for targeted updates.")
    title: str = Field(..., description="The job title.")
    company: str = Field(..., description="The name of the company.")
    location: str = Field(..., description="The location of the company or work mode.")
    period: Period
    responsibilities: List[str] = Field(..., description="A list of key responsibilities and achievements.")
    updated_at: datetime = Field(default_factory=datetime.utcnow)

class ProjectItem(BaseModel):
    uid: str = Field(default_factory=_uid, description="Stable identifier for targeted updates.")
    title: str = Field(..., description="The title of the project.")
    technologies: List[str]
    period: Period
    description: List[str] = Field(..., description="Bullet points describing the project.")
    updated_at: datetime = Field(default_factory=datetime.utcnow)

class ContactInfo(BaseModel):
    name: str = Field(..., description="The full name of the individual.")
    phone: Optional[str] = Field(None, description="The phone number.")
    email: EmailStr = Field(..., description="The email address.")
    linkedin: Optional[HttpUrl] = Field(None, description="The LinkedIn profile URL.")
    github: Optional[HttpUrl] = Field(None, description="The GitHub profile URL.")

class UserInfoBase(BaseModel):
    contact_information: ContactInfo
    summary: str = ""
    education: List[EducationItem] = []
    experience: List[ExperienceItem] = []
    projects: List[ProjectItem] = []
    achievements: List[str] = []
    technical_skills: Dict[str, List[str]] = {}

class ProfileSchema(UserInfoBase):
    """The root model for a user's master profile."""
    id: PyObjectId = Field(default_factory=PyObjectId, alias="_id")
    user_id: PyObjectId = Field(..., description="The ObjectId of the user in the users collection.")
    class Config:
        populate_by_name = True
        arbitrary_types_allowed = True
        json_encoders = {ObjectId: str}

class ResumeSchema(UserInfoBase):
    """
    A modular Pydantic schema for Early Career Resume.
    """
    metadata: Metadata
    class Config:
        title = "Early Career Resume Schema"
        populate_by_name = True
        arbitrary_types_allowed = True
        json_encoders = {ObjectId: str}

# --- User Schema ---
class UserBase(BaseModel):
    """Base model for user details."""
    email: EmailStr
    full_name: str
    
class UserCreate(UserBase):
    """Model for creating a new user."""
    password: str

class UserInDB(UserBase):
    """Model for user details as stored in the database."""
    hashed_password: str

class User(UserBase):
    """Model for user details returned to the client."""
    id: PyObjectId = Field(default_factory=PyObjectId, alias="_id")

    class Config:
        # This allows Pydantic to work with MongoDB's _id field
        populate_by_name = True
        arbitrary_types_allowed = True
        json_encoders = {ObjectId: str}

class UserOut(UserBase):
    # expose id as string to clients
    id: str = Field(serialization_alias="_id")

# --- Chat Schema ---
class ChatMessage(BaseModel):
    role: str # "user" or "ai"
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class ChatSession(BaseModel):
    id: PyObjectId = Field(default_factory=PyObjectId, alias="_id")
    user_id: PyObjectId
    created_at: datetime = Field(default_factory=datetime.utcnow)
    messages: List[ChatMessage] = []
    name: Optional[str] = ""
    jd_id: Optional[PyObjectId] = Field(None)

    class Config:
        populate_by_name = True
        arbitrary_types_allowed = True
        json_encoders = {ObjectId: str}

