from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field

from schemas.schemas import ResumeSchema

# Used for parsing JD, so we don't have to fetch the entire JD again and again
class JDParserOut(BaseModel):
    summary: str = Field(description="Summary of the provided JD")
    key_responsibilities: List[str] = Field(description="List of Responsibilities provided in the JD")
    required_skills: List[str] = Field(description="Key Skills mentioned in the JD")

# Used for Resume Generator Agent, either respond with appropriate resume json else with a question
class ResumeQnA(BaseModel):
    question: str = Field(description="Question to be asked to the user")

class ResumeAgentSchema(BaseModel):
    output: Union[ResumeSchema, ResumeQnA]