# main_resume_schema.py

from datetime import date, datetime
from typing import List, Optional, Dict
from pydantic import BaseModel, Field, EmailStr, HttpUrl, model_validator

class Period(BaseModel):
    """
    Represents a period of time with a start and an optional end date.
    - Uses 'date' type for machine-readable and validatable dates.
    - Ensures end_date is not before start_date.
    """
    start_date: date = Field(..., description="The start date of the period.")
    end_date: Optional[date] = Field(None, description="The end date of the period. Null if ongoing.")

    @model_validator(mode="after")
    def check_dates(cls, values):
        start_date, end_date = values.get('start_date'), values.get('end_date')
        if end_date and start_date and end_date < start_date:
            raise ValueError("end_date cannot be before start_date")
        return values

class Metadata(BaseModel):
    """Metadata about the resume document itself."""
    version: str = "1.0"
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    target_role: Optional[str] = None
    language: str = "en-US"


class Summary(BaseModel):
    """Wrapper for the professional summary text."""
    text: str

class Achievements(BaseModel):
    """Wrapper for the list of achievements."""
    items: List[str]

class EducationItem(BaseModel):
    institution: str = Field(..., description="Name of the educational institution.")
    location: str = Field(..., description="Location of the institution.")
    degree: str = Field(..., description="The degree or program pursued.")
    details: Optional[str] = Field(None, description="Academic result (e.g., CGPA, percentage).")
    period: Period

class ExperienceItem(BaseModel):
    title: str = Field(..., description="The job title.")
    company: str = Field(..., description="The name of the company.")
    location: str = Field(..., description="The location of the company or work mode.")
    period: Period
    responsibilities: List[str] = Field(..., description="A list of key responsibilities and achievements.")

class ProjectItem(BaseModel):
    title: str = Field(..., description="The title of the project.")
    technologies: List[str]
    period: Period
    description: List[str] = Field(..., description="Bullet points describing the project.")

class ContactInfo(BaseModel):
    name: str = Field(..., description="The full name of the individual.")
    phone: str = Field(..., description="The phone number.")
    email: EmailStr = Field(..., description="The email address.")
    linkedin: Optional[HttpUrl] = Field(None, description="The LinkedIn profile URL.")
    github: Optional[HttpUrl] = Field(None, description="The GitHub profile URL.")


class ResumeSchema(BaseModel):
    """
    A modular Pydantic schema for a professional resume, updated with
    structured periods, flexible skills, and wrapper objects.
    """
    metadata: Metadata

    contact_information: ContactInfo
    summary: Summary
    education: List[EducationItem]
    experience: List[ExperienceItem]
    projects: List[ProjectItem]
    achievements: Achievements
    technical_skills: Dict[str, List[str]]

    class Config:
        title = "Early Career Resume Schema"