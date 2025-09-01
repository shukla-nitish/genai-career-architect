from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field

# Used for parsing JD, so we don't have to fetch the entire JD again and again
class JDParserOut(BaseModel):
    summary: str = Field(description="Summary of the provided JD")
    key_responsibilities: List[str] = Field(description="List of Responsibilities provided in the JD")
    required_skills: List[str] = Field(description="Key Skills mentioned in the JD")

# Used for Resume Generator Agent, either respond with appropriate resume json else with a question
class QuestionRequired(BaseModel):
    is_content_enough: str = Field(description="Whether the given content is enough to build resume or not.")
    prompt: str = Field(description="If the content is not enough, then what info is required from the user.")

class ResumeQnA(BaseModel):
    question: str = Field(description="Question to be asked to the user")
    
'''class SummarySchema(BaseModel):
    summary: str = Field(description="Summary of the User Profile")
    achievements: List[str] = Field(description="List of User achievments")
    technical_skills: Dict[str, List[str]] = Field(description="Dictionary of technical skills, Broad skill: [Specifc skill 1, Specific skill 2, ...]")

class ResumeParserSchema(BaseModel):
    output: Union[ProjectItem, ExperienceItem, EducationItem, ContactInfo, SummarySchema]

class ToolPlanner(BaseModel):
    plan: List[Dict[str, str]] = Field(description="List of tool calls, [{'tool': Tool 1, 'prompt': Prompt}, {'tool': Tool 2, 'prompt': Prompt}, ...]")

class PlanOrQuestion(BaseModel):
    output: Union[ToolPlanner, ResumeQnA]'''