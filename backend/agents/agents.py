import os
import re
import json
from typing import List, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from agents.tools import profile_tools

from agents.response_schemas import JDParserOut, QuestionRequired, ResumeQnA
from schemas.schemas import ResumeSchema
from agents.prompts import resume_question_prompt, resume_parser_prompt

# --- Agent State ---
# This is the "memory" of our agent. It holds the conversation history and user ID.

class AgentState(TypedDict):
    messages: List[BaseMessage]
    user_id: str

class BasicState(TypedDict):
    messages: List[BaseMessage]

# --- LLM Initialization ---
llm = ChatOpenAI(
    model="mistralai/mistral-small-3.2-24b-instruct:free", # Or any other model you prefer from OpenRouter
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0,
    # headers={"HTTP-Referer": "http://localhost"} # Recommended by OpenRouter for local dev
)

def jd_summary_agent():
    
    agent = llm.with_structured_output(JDParserOut)
    
    return agent

def response_parser(response, class_def):
    #print(response)
    response = re.search(r"(\{.*\}|\[.*\])", response, re.DOTALL) # Find the first {...} or [...]
    response = response.group(1)
    #print(response)
    response = json.loads(response)
    response = class_def.model_validate(response)
    return response

def resume_generator_agent():
    def call_model(state: BasicState):
        messages = state["messages"]
        #print(messages)
        response = llm.invoke(messages).content
        #print(response)
        response = response_parser(response, QuestionRequired)
        return {"messages": [response]}
    
    def ask_question(state: BasicState):
        print("===================== ASKING QUESTION ===========================")
        message = state["messages"][0].model_dump()["prompt"]
        prompt = resume_question_prompt + "\n\n" + message
        response = llm.invoke(prompt).content
        response = response_parser(response, ResumeQnA)
        #print(response)
        return {"messages": [response]}
    
    def make_resume(state: BasicState):
        print("===================== MAKING RESUME =============================")
        message = state["messages"][0].model_dump()["prompt"]
        prompt = resume_parser_prompt + "\n\n" + message
        response = llm.invoke(prompt).content
        response = response_parser(response, ResumeSchema)
        #print(response)
        return {"messages": [response]}
    
    def question_or_not(state: BasicState):
        message = state["messages"][0].model_dump()["is_content_enough"].lower()
        if message == "yes": return "make_resume"
        return "ask_question"
    
    workflow = StateGraph(BasicState)
    workflow.add_node("call_model", call_model)
    workflow.add_node("make_resume", make_resume)
    workflow.add_node("ask_question", ask_question)
    
    workflow.add_conditional_edges("call_model", question_or_not, {"make_resume": "make_resume", "ask_question": "ask_question"})
    workflow.add_edge("make_resume", END)
    workflow.add_edge("ask_question", END)

    workflow.set_entry_point("call_model")
    
    agent = workflow.compile()
    
    return agent

def thinking_agent():
    
    # Bind our tools (functions) to the LLM, so it knows what it can call.
    llm_with_tools = llm.bind_tools(profile_tools)
    
    # --- Agent Nodes ---

    def call_model_node(state: AgentState):
        """
        The primary "thinking" node. It calls the LLM with the conversation history.
        If the LLM decides to call a tool, this node will also create the
        human-readable proposal message for the user to confirm.
        """
        print("--- CALLING MODEL ---")
        messages = state["messages"]
        
        # Add the user_id to the tool arguments if any tool is called.
        # This is a bit of a workaround to inject context into the tool call.
        # In a more advanced setup, you might handle this differently.
        for message in reversed(messages):
            if hasattr(message, "tool_calls") and message.tool_calls:
                for tool_call in message.tool_calls:
                    tool_call['args']['user_id'] = state['user_id']

        response = llm_with_tools.invoke(messages)

        # If the model wants to call a tool, we intercept it and ask for confirmation.
        if response.tool_calls:
            print(f"--- MODEL PROPOSED TOOL CALL: {response.tool_calls} ---")
            proposal = f"Okay, I'm ready to make the following update:\n\n"
            for tool_call in response.tool_calls:
                proposal += f"**Action:** Add {tool_call['name'].split('_')[-1]}\n"
                # Exclude user_id from the user-facing proposal
                args_for_display = {k: v for k, v in tool_call['args'].items() if k != 'user_id'}
                for key, value in args_for_display.items():
                    proposal += f"**{key.replace('_', ' ').capitalize()}:** {value}\n"
            proposal += "\nIs this correct? (yes/no)"
            
            # We add the original tool-calling message from the LLM to the history,
            # and then we add our new confirmation question.
            return {"messages": messages + [response, AIMessage(content=proposal)]}

        # If no tool is called, just return the direct response.
        return {"messages": messages + [response]}

    # --- Conditional Edges (Routers) ---

    def router(state: AgentState):
        """
        This is the main router of our graph. It inspects the last few messages
        to decide where to go next.
        """
        print("--- ROUTING ---")
        # Check the last message from the AI.
        messages = state["messages"]
        last_message = messages[-1] if messages else None
        
        # If the last AI message was a proposal with a pending tool call...
        if len(messages) > 1 and hasattr(messages[-2], "tool_calls") and messages[-2].tool_calls:
            # ...check the user's latest response for confirmation.
            user_message = last_message.content.lower()
            if "yes" in user_message:
                print("--- ROUTE: CONFIRMED, EXECUTING TOOL ---")
                return "execute_tool"
            else:
                print("--- ROUTE: DENIED, RE-PROMPTING ---")
                # The user said no, so we add a message asking for clarification
                # and loop back to the model to try again.
                clarification_msg = AIMessage(content="My apologies. Please describe the information again, and I will re-process it.")
                state["messages"].append(clarification_msg)
                return "call_model"

        # If the last message was the result of a tool execution...
        if isinstance(last_message, ToolMessage):
            print("--- ROUTE: TOOL EXECUTED, CONTINUING CONVERSATION ---")
            # After a tool runs, we go back to the model to generate a summary response.
            return "call_model"

        # Otherwise, the conversation is over for this turn.
        print("--- ROUTE: END OF TURN ---")
        return "end"


    # --- Graph Definition ---
    workflow = StateGraph(AgentState)

    # We define the nodes. The ToolNode is pre-built and just needs our list of tools.
    workflow.add_node("call_model", call_model_node)
    tool_node = ToolNode(profile_tools)
    workflow.add_node("execute_tool", tool_node)

    # The graph starts by calling the model.
    workflow.set_entry_point("call_model")

    # We define the routing logic.
    workflow.add_conditional_edges(
        "call_model",
        router,
        {
            "execute_tool": "execute_tool",
            "call_model": "call_model", # Loop back on denial
            "end": END,
        },
    )

    # After a tool is executed, the result is passed back to the model to be processed.
    workflow.add_edge("execute_tool", "call_model")

    # Compile the final graph.
    app = workflow.compile()
    print("✅ LangGraph agent compiled successfully.")
    return app
