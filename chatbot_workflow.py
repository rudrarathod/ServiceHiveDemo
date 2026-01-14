import os
from dotenv import load_dotenv

# # Load environment variables
load_dotenv()

# 2. Define Knowledge Base Content
# We ensure the file exists with the required content.

kb_path = r"./knowledge_base.md"
kb_content = """# AutoStream Knowledge Base

## Product Overview
AutoStream is a SaaS product that provides automated video editing tools for content creators.
It helps creators edit videos faster with AI-assisted features.

## Pricing & Features

### Basic Plan
- Price: $29/month
- Video Limit: 10 videos/month
- Output Quality: 720p resolution
- Best For: Beginners and casual creators

### Pro Plan
- Price: $79/month
- Video Limit: Unlimited videos
- Output Quality: 4K resolution
- Includes AI Captions: Yes
- Best For: Professional creators who publish frequently

## Company Policies

### Refund Policy
- Refunds are not available after 7 days from purchase.

### Customer Support
- 24/7 support is available only on the Pro plan.
- Basic plan users get standard support (non-24/7).
"""

# Write to file to ensure it's up to date for this demo
os.makedirs(os.path.dirname(kb_path), exist_ok=True)
with open(kb_path, "w", encoding="utf-8") as f:
    f.write(kb_content)

print(f"Knowledge base saved to: {kb_path}")

# 3. Initialize Vector Store and Retriever
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load Document
loader = TextLoader(kb_path, encoding="utf-8")
documents = loader.load()

# Split Text
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Embed and Store
# We use a local embedding model to be provider-agnostic for the vector store
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectorstore = FAISS.from_documents(docs, embedding_model)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

print("Vector store initialized successfully.")

# 4. Implement LLM Provider (Toggle by Uncommenting)
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama # Fallback for older installs

# ==========================================
# OPTION 1: GEMINI (Commented Out)
# ==========================================
# os.environ["GOOGLE_API_KEY"] = "Your-Google-API-Key-Here"

# # Initialize Gemini model
# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.0-flash-lite",
#     temperature=0.7
# )

# print("✅ Gemini LLM initialized!")


# ==========================================
# OPTION 2: OPENAI (Commented Out)
# ==========================================
# # Install OpenAI package
# # %pip install -q openai langchain-openai

# # Replace the Gemini LLM initialization with OpenAI
# from langchain_openai import ChatOpenAI

# # Set your OpenAI API key
# os.environ["OPENAI_API_KEY"] = "Your-OpenAI-API-Key-Here"

# # Initialize ChatGPT 4o mini
# llm = ChatOpenAI(
#     model="gpt-4o-mini",
#     temperature=0.7
# )

# print("✅ ChatGPT 4o mini initialized!")


# ==========================================
# OPTION 3: OLLAMA (Active)
# ==========================================
from langchain_ollama import ChatOllama

# Initialize Ollama model
llm = ChatOllama(
    model="gemma3:4b",
    temperature=0.7
)

print("✅ Ollama Gemma3 model initialized!")

# 5. Define Chatbot State Schema
from typing import TypedDict, List, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
import operator

class GraphState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add] # Append-only message history
    intent: str

    # Lead Capture Fields
    user_name: str
    user_email: str
    user_platform: str
    lead_captured: bool
    lead_capture_active: bool # Flag to keep user in the capture loop
    unrelated_answer_count: int # Track consecutive unrelated answers

print("State schema defined.")

# 6. Nodes & Logic: Intent, RAG, Lead Capture, Tool

# --- Imports for Proper Message Typing ---
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# --- A. Intent Classification Node ---
def classify_intent(state: GraphState):
    """
    Classifies the user's intent based on the latest message.
    """
    messages = state["messages"]
    last_message = messages[-1].content

    # --- LOGIC CHANGE: Check for Active Lead Capture and Bypass ---
    # If we are in the middle of a form, we don't want to classify "rudra" as greeting.
    if state.get("lead_capture_active") and not state.get("lead_captured"):
        # Optional: Allow user to break out
        if last_message.lower().strip() in ["cancel", "stop", "quit", "exit", "abort"]:
             print("Intent: Cancel Lead Capture")
             return {"intent": "cancel_lead", "lead_capture_active": False}

        print("Intent: Lead Followup (Bypassing Classifier)")
        return {"intent": "lead_followup"}

    # --- Standard Classifier ---

    # Simple classification prompt
    system_prompt = """
        You are an intent classifier for AutoStream.

        Task:
        Classify the user's message into EXACTLY ONE of the following categories:

        1) Greeting
        - Casual greetings or small talk (e.g., "hi", "hello", "how are you?", "good morning").

        2) ProductQuery
        - Questions about AutoStream pricing, features, plans, policies, usage, limits, comparisons, etc.
        - The user is asking for information but NOT explicitly trying to buy/upgrade right now.

        3) HighIntent
        - The user clearly wants to buy, subscribe, sign up, upgrade, or start a plan.
        - Examples: "I want to purchase", "upgrade me", "sign me up", "subscribe now".

        Rules:
        - Output ONLY the category name: Greeting OR ProductQuery OR HighIntent.
        - Do NOT explain your reasoning.
        - Do NOT output anything else (no punctuation, no extra text).
    """


    # Explicitly construct message list
    prompt_messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=last_message)
    ]

    # Invoke LLM directly
    response = llm.invoke(prompt_messages)
    intent = response.content.strip()

    # Mapping to simpler keys
    if "Product" in intent or "Features" in intent:
        normalized_intent = "product_query"
    elif "High" in intent or "buy" in intent.lower() or "sign up" in intent.lower():
        normalized_intent = "high_intent"
    else:
        normalized_intent = "greeting"

    # print(f"Detected Intent: {normalized_intent}")
    return {"intent": normalized_intent}


# --- B. RAG Response Node ---
def rag_response(state: GraphState):
    """
    Retrieves context and generates an answer for product queries.
    """
    messages = state["messages"]
    last_user_message = messages[-1].content

    # Retrieve relevant docs
    docs = retriever.invoke(last_user_message)
    context = "\n\n".join([d.page_content for d in docs])
    chat_history_str = str([m.content for m in messages[-(min(len(messages), 5)):]])

    # System prompt for RAG
    # Using format() to inject context dynamically into a SystemMessage
    rag_template = """
        You are AutoStream's helpful support assistant.

        Instructions:
        - Answer the user's question using ONLY the information in the provided Context.
        - Use Chat History only to understand what the user is referring to (pronouns, follow-ups), not as a source of facts.
        - If the answer is not clearly present in the Context, respond exactly: "I don't know based on the provided context."
        - Keep the answer clear, concise, and user-friendly.
        - Do not mention "Context" or "Chat History" in your response.

        Context:
        {context}

        Chat History (last few turns):
        {chat_history}

        User Question:
        {question}

        Answer:
    """


    formatted_system_prompt = rag_template.format(
        context=context,
        chat_history=chat_history_str,
        question=last_user_message
    )

    prompt_messages = [
        SystemMessage(content=formatted_system_prompt),
        HumanMessage(content=last_user_message)
    ]

    response = llm.invoke(prompt_messages)

    # Response is already an AIMessage object or compatible
    return {"messages": [response]}


# --- C. Lead Capture Node (Refactored with LLM Extraction + If-Else Logic) ---
def lead_capture(state: GraphState):
    """
    Manages the lead capture dialogue. Uses LLM to extract info, Python logic to decide next step.
    """
    messages = state["messages"]
    last_message = messages[-1].content

    # Current state of fields
    name = state.get("user_name")
    email = state.get("user_email")
    platform = state.get("user_platform")

    # --- STEP 1: Use LLM to Extract Information from User Message ---
    extraction_prompt = f"""
You are a data extraction assistant. Extract lead information from the user's message.

User message: "{last_message}"

Extract the following if present:
1. Name: A person's name (e.g., "John", "Rudra Rathod", "Alice")
2. Email: A valid email address (must contain @ and domain)
3. Platform: A social media platform (YouTube, Instagram, TikTok, Facebook, LinkedIn, Twitter, Snapchat, etc.)

Output format (use "NONE" if not found):
NAME: <extracted_name or NONE>
EMAIL: <extracted_email or NONE>
PLATFORM: <extracted_platform or NONE>

Examples:
Input: "Rudra"
Output:
NAME: Rudra
EMAIL: NONE
PLATFORM: NONE

Input: "my email is test@gmail.com"
Output:
NAME: NONE
EMAIL: test@gmail.com
PLATFORM: NONE

Input: "I use YouTube"
Output:
NAME: NONE
EMAIL: NONE
PLATFORM: YouTube
"""

    # Invoke LLM for extraction
    extraction_response = llm.invoke([SystemMessage(content=extraction_prompt)])
    extracted_text = extraction_response.content.strip()

    # print(f"DEBUG Extraction: {extracted_text}")

    # Parse the extraction
    extracted_name = None
    extracted_email = None
    extracted_platform = None

    for line in extracted_text.split("\n"):
        line = line.strip()
        if line.startswith("NAME:"):
            val = line.split(":", 1)[1].strip()
            if val.upper() not in ["NONE", "N/A", "NULL"]:
                extracted_name = val
        elif line.startswith("EMAIL:"):
            val = line.split(":", 1)[1].strip()
            if val.upper() not in ["NONE", "N/A", "NULL"] and "@" in val:
                extracted_email = val
        elif line.startswith("PLATFORM:"):
            val = line.split(":", 1)[1].strip()
            if val.upper() not in ["NONE", "N/A", "NULL"]:
                extracted_platform = val

    # --- STEP 2: Check for Unrelated Answers ---
    # If nothing was extracted AND we still have missing fields, user gave unrelated answer
    nothing_extracted = (extracted_name is None and extracted_email is None and extracted_platform is None)
    has_missing_fields = (name is None or email is None or platform is None)

    # Get current unrelated answer count
    unrelated_count = state.get("unrelated_answer_count", 0)

    if nothing_extracted and has_missing_fields:
        # Increment unrelated answer counter
        unrelated_count += 1

        # Check if user has given 2 unrelated answers in a row
        if unrelated_count >= 2:
            # print(f"DEBUG: User gave {unrelated_count} unrelated answers. Exiting lead capture and answering question.")

            # Answer the user's question using the LLM
            answer_prompt = f"""
You are AutoStream's helpful assistant. The user was in the middle of registration but asked an unrelated question twice.
Answer their question helpfully and naturally, then let them know they can return to complete registration anytime.

User's question: "{last_message}"

Instructions:
- Answer the question directly and helpfully
- Keep it brief and conversational
- At the end, mention: "Feel free to ask if you'd like to continue with registration!"

Answer:
"""
            # Get response from LLM
            answer_response = llm.invoke([SystemMessage(content=answer_prompt)])

            # Exit lead capture mode and provide the answer
            return {
                "user_name": name,
                "user_email": email,
                "user_platform": platform,
                "lead_capture_active": False,
                "unrelated_answer_count": 0,  # Reset counter
                "messages": [answer_response]  # Provide the answer
            }

        # First unrelated answer - politely redirect
        if not name:
            next_msg = "I'd be happy to help with that after we complete your registration! First, could you please tell me your name?"
        elif not email:
            next_msg = f"I appreciate your question! Let's finish getting you set up first. {name}, what's your email address?"
        elif not platform:
            next_msg = f"Great question! We'll cover that shortly. First, which platform do you create content on?"

        # Return with incremented counter
        return {
            "user_name": name,
            "user_email": email,
            "user_platform": platform,
            "messages": [AIMessage(content=next_msg)],
            "lead_capture_active": True,
            "unrelated_answer_count": unrelated_count
        }

    # --- STEP 3: Update State with Extracted Info ---
    # User gave a relevant answer, reset unrelated counter
    unrelated_count = 0

    if extracted_name and not name:
        name = extracted_name
    if extracted_email and not email:
        email = extracted_email
    if extracted_platform and not platform:
        platform = extracted_platform

    # --- STEP 4: Use If-Else Logic to Determine Next Step ---
    if not name:
        # Need name
        next_msg = "Great! To get started, could you please tell me your name?"
    elif not email:
        # Have name, need email
        next_msg = f"Thanks {name}! What's your email address?"
    elif not platform:
        # Have name and email, need platform
        next_msg = f"Perfect! Which platform do you primarily create content on (e.g., YouTube, Instagram, TikTok)?"
    else:
        # All fields collected
        next_msg = "COMPLETE"

    # --- STEP 5: Return Updated State ---
    state_update = {
        "user_name": name,
        "user_email": email,
        "user_platform": platform,
        "unrelated_answer_count": unrelated_count  # Update counter
    }

    if next_msg == "COMPLETE":
        # All data collected, ready for submission
        return {**state_update, "lead_captured": True, "lead_capture_active": False}
    else:
        # Still collecting data
        return {**state_update, "messages": [AIMessage(content=next_msg)], "lead_capture_active": True}


# --- D. Tool Node ---
def mock_lead_capture(name, email, platform):
    return f"✅ SUCCESS: Lead captured! Name: {name}, Email: {email}, Platform: {platform}"

def submit_lead(state: GraphState):
    res = mock_lead_capture(state["user_name"], state["user_email"], state["user_platform"])
    # Ensure capture is flagged as done
    return {"messages": [AIMessage(content=res)], "lead_captured": True, "lead_capture_active": False}


# --- E. Greeting/Casual Node ---
def casual_chat(state: GraphState):
    messages = state["messages"]
    last_msg = messages[-1] # This is a BaseMessage

    sys_msg = SystemMessage(content="You are a friendly assistant for AutoStream. Keep it brief and helpful.")

    # We pass explicit message objects
    response = llm.invoke([sys_msg, last_msg])

    return {"messages": [response]}

# 7. Build LangGraph Workflow
from langgraph.graph import StateGraph, END

workflow = StateGraph(GraphState)

# Add Nodes
workflow.add_node("classifier", classify_intent)
workflow.add_node("rag_agent", rag_response)
workflow.add_node("lead_agent", lead_capture)
workflow.add_node("submit_tool", submit_lead)
workflow.add_node("casual_agent", casual_chat)

# Define Router Logic using Edges
def route_intent(state):
    intent = state["intent"]

    # 1. Handle Explicit Cancellation from Lead Capture
    if intent == "cancel_lead":
        return "casual_agent"

    # 2. Check for active lead capture mode first
    is_active = state.get("lead_capture_active")
    if is_active and not state.get("lead_captured"):
        return "lead_agent"

    # 3. Check for partial lead data to maintain "trap" in lead capture flow (fallback)
    has_partial_data = (state.get("user_name") or state.get("user_email") or state.get("user_platform"))
    is_complete = state.get("lead_captured")
    if has_partial_data and not is_complete:
        return "lead_agent"

    # 4. Standard routing based on classifier
    if intent == "high_intent":
        return "lead_agent"
    elif intent == "product_query":
        return "rag_agent"
    else:
        return "casual_agent"

def route_lead_process(state):
    # After lead_agent runs, check if we are done.
    if state.get("user_name") and state.get("user_email") and state.get("user_platform"):
        return "submit_tool"
    else:
        return END

workflow.set_entry_point("classifier")

# FIXED: The keys in the mapping dictionary must match the RETURN VALUES of route_intent
workflow.add_conditional_edges(
    "classifier",
    route_intent,
    {
        "lead_agent": "lead_agent",
        "rag_agent": "rag_agent",
        "casual_agent": "casual_agent"
    }
)

workflow.add_conditional_edges(
    "lead_agent",
    route_lead_process,
    {
        "submit_tool": "submit_tool",
        END: END
    }
)

workflow.add_edge("rag_agent", END)
workflow.add_edge("casual_agent", END)
workflow.add_edge("submit_tool", END)

# Compile
app = workflow.compile()
print("LangGraph compiled successfully.")

# display(app)

# 8. Run Interactive Chat Loop
from IPython.display import Image, display

def run_chat_session():
    # Initialize State
    # Initial State
    current_state = {
        "messages": [],
        "intent": "",
        "user_name": None,
        "user_email": None,
        "user_platform": None,
        "lead_captured": False,
        "lead_capture_active": False, # Initialize safely
        "unrelated_answer_count": 0  # Initialize counter
    }

    print("🤖 AutoStream Chatbot Online (Type 'quit' to exit)")
    print("-" * 50)

    while True:
        try:
            user_input = input("You: ")
            # print(f"You: {user_input}")
            if user_input.lower() in ["quit", "exit"]:
                print("Goodbye!")
                break

            # Update messages in state (Append user message)
            current_state["messages"].append(HumanMessage(content=user_input))

            # Keep buffer small (last 6 messages max for memory context in logic)
            if len(current_state["messages"]) > 6:
                current_state["messages"] = current_state["messages"][-6:]

            # Run Graph
            print("Thinking...", end="\r")
            result = app.invoke(current_state)

            # Extract response
            # The result state contains the *updated* messages list.
            updated_messages = result["messages"]
            last_msg = updated_messages[-1]

            print(f"Assistant: {last_msg.content}")
            print("-" * 50)

            # Update our local state tracker for the next loop
            current_state = result

            # Check for lead completion to exit
            if current_state.get("lead_captured"):
                print("Thanks! We have received your details. Goodbye!")
                break

        except Exception as e:
            print(f"Error: {e}")
            break


# Run the loop
run_chat_session()