from langchain_core.tools import tool
from bson import ObjectId
from database import profile_collection
from schemas.schemas import EducationItem, ExperienceItem, ProjectItem
from langchain.tools.tavily_search import TavilySearchResults
from agents.vector_db import embed_project, embed_work_experience

# Note: We are creating a separate tool for each section of the resume.
# This makes the LLM's job easier, as it only needs to focus on one schema at a time.

@tool
def add_work_experience(user_id: str, experience: ExperienceItem) -> str:
    """
    Adds a new work experience item to a user's profile.
    Use this tool when a user wants to add a new job or role.
    """
    profile_collection.update_one(
        {"user_id": ObjectId(user_id)},
        {"$push": {"experience": experience.model_dump()}}
    )
    # Add to vector DB
    embed_work_experience(user_id, experience.model_dump())
    return f"Successfully added new experience: {experience.title} at {experience.company}."

@tool
def add_education(user_id: str, education: EducationItem) -> str:
    """
    Adds a new education item to a user's profile.
    Use this tool when a user wants to add a new school, degree, or course.
    """
    profile_collection.update_one(
        {"user_id": ObjectId(user_id)},
        {"$push": {"education": education.model_dump()}}
    )
    return f"Successfully added new education: {education.degree} from {education.institution}."

@tool
def add_project(user_id: str, project: ProjectItem) -> str:
    """
    Adds a new project to a user's profile.
    Use this tool when a user wants to add a personal or professional project.
    """
    profile_collection.update_one(
        {"user_id": ObjectId(user_id)},
        {"$push": {"projects": project.model_dump()}}
    )
    # Add to vector DB
    embed_project(user_id, project.model_dump())
    return f"Successfully added new project: {project.title}."

# Initialize the Tavily web search tool
web_search_tool = TavilySearchResults(
    max_results=5,
    description="A search engine for finding up-to-date information, including interview questions and code examples."
)


# Combine all tools into a list for the agent
profile_tools = [add_work_experience, add_education, add_project, web_search_tool]