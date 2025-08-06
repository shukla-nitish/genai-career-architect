import os
from datetime import timedelta
from typing import Annotated, List

from auth import (ACCESS_TOKEN_EXPIRE_MINUTES, create_access_token,
                  decode_access_token, get_password_hash, verify_password)
from database import user_collection
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr, Field
from bson import ObjectId

# --- FastAPI App Initialization ---
app = FastAPI(title="AI Career Architect API")

# --- Pydantic Models ---
# These models define the structure of the data for requests and responses.
# FastAPI uses them for validation, serialization, and documentation.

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
    id: str = Field(alias="_id")

    class Config:
        # This allows Pydantic to work with MongoDB's _id field
        populate_by_name = True
        arbitrary_types_allowed = True
        json_encoders = {ObjectId: str}

class Token(BaseModel):
    """Model for the access token response."""
    access_token: str
    token_type: str

class ProfileIntakeRequest(BaseModel):
    """Model for the conversational profile intake request."""
    text: str

#--- User & Security Functions ---

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]):
    """
    Dependency to get the current user from a token.
    Decodes the token, retrieves the user from the DB, and returns the user object.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    token_data = decode_access_token(token)
    if token_data is None:
        raise credentials_exception
    
    user = user_collection.find_one({"email": token_data.email})
    
    if user is None:
        raise credentials_exception
    
    # Convert MongoDB's _id to a string for the Pydantic model
    user["_id"] = str(user["_id"])
    return User(**user)

# --- API Endpoints ---

@app.post("/signup", response_model=User)
def create_user(user_in: UserCreate):
    """
    Endpoint for new user registration.
    """
    db_user = user_collection.find_one({"email": user_in.email})
    if db_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )
    
    hashed_password = get_password_hash(user_in.password)
    user_doc = {
        "email": user_in.email,
        "full_name": user_in.full_name,
        "hashed_password": hashed_password,
        # Initialize empty fields for the master profile
        "education": [],
        "work_experience": [],
        "certifications": [],
        "skills": []
    }
    
    result = user_collection.insert_one(user_doc)
    created_user = user_collection.find_one({"_id": result.inserted_id})
    created_user["_id"] = str(created_user["_id"])
    
    return User(**created_user)


@app.post("/login", response_model=Token)
def login_for_access_token(form_data: Annotated[OAuth2PasswordRequestForm, Depends()]):
    """
    Endpoint for user login. Verifies credentials and returns a JWT token.
    """
    user = user_collection.find_one({"email": form_data.username})
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user["email"]}, expires_delta=access_token_expires
    )
    
    return {"access_token": access_token, "token_type": "bearer"}


@app.get("/users/me", response_model=User)
async def read_users_me(current_user: Annotated[User, Depends(get_current_user)]):
    """
    Fetches the profile of the currently logged-in user. This is a protected endpoint.
    """
    return current_user


@app.post("/profile/intake")
async def conversational_profile_intake(
    request: ProfileIntakeRequest,
    current_user: Annotated[User, Depends(get_current_user)]
):
    """
    Placeholder for conversational profile intake.
    This is where we will call our LangGraph agent.
    """
    # **Future work will happen here!**
    # 1. Get embedding for request.text
    # 2. Use an LLM to parse the text and extract structured data (e.g., a new job).
    # 3. Update the user's document in MongoDB with the structured data.
    # 4. Store the embedding of the raw text in FAISS.
    
    print(f"Received intake text from {current_user.email}: '{request.text}'")
    
    return {
        "message": "Text received. Processing logic will be implemented here.",
        "user": current_user.email,
        "text_received": request.text
    }

