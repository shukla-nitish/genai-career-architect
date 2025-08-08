from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class JDParserOut(BaseModel):
    summary: str = Field(description="Summary of the provided JD")
    key_responsibilities: List[str] = Field(description="List of Responsibilities provided in the JD")
    required_skills: List[str] = Field(description="Key Skills mentioned in the JD")