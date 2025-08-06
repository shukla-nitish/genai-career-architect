# backend/auth.py

from datetime import datetime, timedelta, timezone
from typing import Optional

from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

# --- Configuration ---
# This should be a secret key stored securely, not hardcoded.
# We're hardcoding it here for simplicity.
SECRET_KEY = "a_very_secret_key_for_your_project"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# --- Pydantic Models ---
class TokenData(BaseModel):
    """Pydantic model for the data stored in the JWT token."""
    email: Optional[str] = None

# --- Password Hashing ---
# This sets up the password hashing context.
# We specify that bcrypt is the algorithm to use.
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verifies that a plain text password matches a hashed password.

    Args:
        plain_password: The password entered by the user.
        hashed_password: The password stored in our database.

    Returns:
        True if the passwords match, False otherwise.
    """
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    """
    Hashes a plain text password.

    Args:
        password: The plain text password to hash.

    Returns:
        The hashed password as a string.
    """
    return pwd_context.hash(password)

# --- JWT Token Creation ---
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Creates a new JWT access token.

    Args:
        data: The data to encode in the token (e.g., user's email).
        expires_delta: An optional timedelta to set the token's expiry.

    Returns:
        The encoded JWT token as a string.
    """
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        # Default expiration time if not provided
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
    
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def decode_access_token(token: str) -> TokenData:
    """
    Decodes the access token and validates it.

    Args:
        token: The JWT token string.

    Returns:
        The data stored in the token.
    
    Raises:
        HTTPException: If the token is invalid or expired.
    """
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            # This is the case where the token is invalid
            raise JWTError()
        token_data = TokenData(email=email)
    except JWTError:
        # This will catch invalid tokens, expired tokens, etc.
        # We will handle this exception in the dependency function.
        return None
    return token_data