from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from collections import OrderedDict
from datetime import datetime
from bson import ObjectId

from agents.agents import resume_generator_agent
from agents.prompts import resume_decider_prompt
from agents.response_schemas import JDParserOut
from agents.vector_db import top_k_search
from db_utils import fetch_conversation, fetch_jd, fetch_profile

def fetch_and_replace_chat(store, user_id, chat_id):
    if user_id not in store:
        # Only keep 10 elements
        if len(store) >= 10: store.popitem(last=False)
        store[user_id] = OrderedDict()
    
    found_chat = True
    if chat_id not in store[user_id]:
        # Only keep 10 elements
        if len(store) >= 10: store.popitem(last=False)
        store[user_id][chat_id] = {"messages": [], "last_accessed": datetime.utcnow()}
        found_chat = False
    
    return store[user_id][chat_id]["messages"], found_chat

def fetch_resume_elements(user_id, chat_id):
    # Need to fetch the chat, user profile based on vector db
    user_id = ObjectId(user_id)
    chat_id = ObjectId(chat_id)
    messages = []
    top_k = 5 # Set this somewhere else
    # Extract JD
    exists, conversation, jd_available, jd_id = fetch_conversation(user_id, chat_id)
    jd_id = ObjectId(jd_id)
    jd = fetch_jd(user_id, jd_id)
    query = jd["summary"] # EXtract User Profile, based on what?
    jd = JDParserOut(summary=jd["summary"], key_responsibilities=jd["key_responsibilities"], required_skills=jd["required_skills"]).model_dump()
    # Currently going with summary
    education, achievments, technical_skills = fetch_profile(user_id) # Fetched from MongoDB
    user_profile = {"education": education, "achievments": achievments, "technical_skills": technical_skills, 
                    "projects": top_k_search(user_id, query, file_type="project", top_k=top_k), 
                    "work_experience": top_k_search(user_id, query, file_type="work_experience", top_k=top_k)} # These will be fetched from Qdrant
    system_prompt = f"{resume_decider_prompt}\n\nJD:\n\"\"\"{str(jd)}\"\"\"\n\nUser Profile:\n\"\"\"{str(user_profile)}\"\"\""
    messages.append(SystemMessage(content=system_prompt))
    # Append the conversation and return
    messages.extend(conversation)
    return messages

def make_orchestrator():
    
    # Initialize all chat agents here
    resume_qna = resume_generator_agent()
    
    # Initialize a naive store
    naive_store = OrderedDict() # Storage for chats, such that we don't have to access chats again and again
    """
    Example element: user_id: {[chat_id: {messages: [], last_accessed: str}]}
    We will store at most 10 users and 10 chats
    """
    
    # Choose the appropriate agent
    def choose_agent(request):
        assert "agent_type" in request, "Request must have a value associated with agent_type"
        assert "user_id" in request, "Request must have a user_id"
        assert "chat_id" in request, "Request must have a chat_id"
        assert "message" in request, "Request must have message from the user"
        
        required_agent = request["agent_type"]
        ai_response = ""
        content = "" # Response to API call
        user_id = str(request["user_id"])
        chat_id = str(request["chat_id"])
        message = request["message"]
        messages = []
        found_chat = False
        
        messages, found_chat = fetch_and_replace_chat(naive_store, user_id, chat_id)
        
        if required_agent == "Resume Generator": # Change this later
            # If messages are not present in store, fetch the conversation
            if not found_chat: messages = fetch_resume_elements(user_id, chat_id)
            messages.append(HumanMessage(content=message))
            # Invoke the LLM
            response = resume_qna.invoke({"messages": messages})
            response = response["messages"][0].model_dump()
            #print(response)
            
            if "question" not in response:
                # generate resume here
                content = str(response)
                content = "Here's your generated document: http://127.0.0.1:8000/files/1.pdf"
                ai_response = ""
                print("********************************** RESUME GENERATED ************************************")
                # Call Resume Generating Function Here.
            else: 
                content = response["question"]
                ai_response = response["question"]
        else:
            raise ValueError(f"Unkown agent_type: {required_agent}")
        
        # Update the naive store
        messages.append(AIMessage(content=ai_response))
        naive_store[user_id][chat_id]["messages"] = messages
        naive_store[user_id][chat_id]["last_accessed"] = datetime.utcnow()
        
        #print(naive_store)
        
        return ai_response, content
    
    return choose_agent
    
    