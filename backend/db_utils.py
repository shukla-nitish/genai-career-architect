from langchain_core.messages import HumanMessage, AIMessage
from bson import ObjectId

from database import chat_collection, jd_collection, user_collection, profile_collection
from schemas.schemas import ChatSession


def fetch_all_chats(user_id):
    # Fetch all conversations associated with user id
    assert type(user_id) == ObjectId, "User ID must be a valid Mongo DB ObjectID"
    chats = list(chat_collection.find({"user_id": user_id}))
    for chat in chats: chat.pop("messages") # No need to send this when retrieving all chats
    chats = [ChatSession(**chat) for chat in chats]
    return chats

def fetch_conversation(user_id, chat_id):
    # Fetch a particular conversation
    assert type(chat_id) == ObjectId, "Chat ID must be a valid Mongo DB ObjectID"
    assert type(user_id) == ObjectId, "User ID must be a valid Mongo DB ObjectID"
    jd_available, jd_id = False, None
    chat = chat_collection.find_one({"_id": chat_id, "user_id": user_id})
    print(chat_id, user_id)
    print(chat)
    # If chat does not exist then return False, and an empty list as placeholder
    if not chat: return False, [], jd_available, jd_id
    chat = ChatSession(**chat)
    # Check if chat has a jd, if it does, then return the id with it
    if chat.jd_id: jd_available, jd_id = True, chat.jd_id
    conversation = chat.messages
    # Convert the entire conversation to Langchain compatible conversation
    for i, msg in enumerate(conversation):
        if msg.role == "user": conversation[i] = HumanMessage(content=msg.content)
        else: conversation[i] = AIMessage(content=msg.content)
    # Return converted chat back
    return True, conversation, jd_available, jd_id

def insert_chat(chat):
    assert isinstance(chat, ChatSession), "Chat must be an instance of ChatSession"
    chat_dump = chat.model_dump(by_alias=True)
    chat_dump["_id"] = ObjectId(chat_dump["_id"])
    chat_dump["user_id"] = ObjectId(chat_dump["user_id"])
    result = chat_collection.insert_one(chat_dump)
    return ObjectId(result.inserted_id)

def push_messages(user_id, chat_id, messages):
    # Push messages to a particular chat
    assert type(chat_id) == ObjectId, "Chat ID must be a valid Mongo DB ObjectID"
    assert type(user_id) == ObjectId, "User ID must be a valid Mongo DB ObjectID"
    assert isinstance(messages, list), "messages must be a valid List object"
    chat_collection.update_one(
        {"_id": chat_id, "user_id": user_id}, # Filter
        {"$addToSet": {"messages": {"$each": messages}}} # Then update
    )

def rename_chat(user_id, chat_id, new_name):
    # Rename a particular chat
    assert type(chat_id) == ObjectId, "Chat ID must be a valid Mongo DB ObjectID"
    assert type(user_id) == ObjectId, "User ID must be a valid Mongo DB ObjectID"
    result = chat_collection.update_one(
        {"_id": chat_id, "user_id": user_id}, # Filter
        {"$set": {"name": new_name}},
    )
    return result.modified_count == 1


def fetch_jd(user_id, jd_id):
    assert type(jd_id) == ObjectId, "Chat ID must be a valid Mongo DB ObjectID"
    assert type(user_id) == ObjectId, "User ID must be a valid Mongo DB ObjectID"
    jd = jd_collection.find_one({"_id": jd_id, "user_id": user_id})
    return jd

def insert_jd(user_id, chat_id, jd):
    assert type(chat_id) == ObjectId, "Chat ID must be a valid Mongo DB ObjectID"
    assert type(user_id) == ObjectId, "User ID must be a valid Mongo DB ObjectID"
    result = jd_collection.insert_one(jd)
    result = chat_collection.update_one(
        {"_id": chat_id, "user_id": user_id},
        {"$set": {"jd_id": result.inserted_id}}
    )
    return result.modified_count == 1