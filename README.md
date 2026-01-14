# AutoStream Chatbot - AI-Powered Lead Capture System

An intelligent chatbot built with LangGraph and LangChain that combines RAG (Retrieval-Augmented Generation) for product queries with a sophisticated lead capture workflow.

## 🎥 Demo Video

Watch the chatbot in action:

**[▶️ View Demo Video](https://drive.google.com/file/d/1FpzG2he_y22t7HtBqY50NtK54Pdk5028/view?usp=sharing)**

<div align="center">
  <a href="https://drive.google.com/file/d/1FpzG2he_y22t7HtBqY50NtK54Pdk5028/view?usp=sharing">
    <img src="https://img.shields.io/badge/Watch-Demo%20Video-red?style=for-the-badge&logo=google-drive" alt="Watch Demo Video"/>
  </a>
</div>

---

## 📂 Local Demo Video

If you have downloaded this repository, you can watch the demo video directly:

<div align="center">
  <video width="480" controls>
    <source src="/rudra_rathod_demo.mp4" type="video/mp4">
    Your browser does not support the video tag.
  </video>
</div>

## 🚀 Features

- **Intent Classification**: Automatically detects user intent (greeting, product query, or high-intent purchase signals)
- **RAG-Powered Product Q&A**: Answers questions using a knowledge base with FAISS vector search
- **Smart Lead Capture**: Extracts user information (name, email, platform) using LLM-based extraction
- **Graceful Exit Handling**: Allows users to ask questions during registration with a 2-strike rule
- **Multi-LLM Support**: Compatible with Ollama (local), Google Gemini, and OpenAI GPT models

## 📋 Prerequisites

- **Python**: 3.10 or higher
- **Ollama** (if using local LLM): [Download Ollama](https://ollama.com)
- **Git**: For cloning the repository

## 🔧 Installation & Setup

### 1. Clone or Download the Project

```bash
cd c:\Users\YourName\Desktop\demo
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

This will install all required packages:

- `langgraph` - Workflow orchestration
- `langchain` - LLM framework
- `faiss-cpu` - Vector search
- `sentence-transformers` - Embeddings
- And other dependencies (see [requirements.txt](requirements.txt))

### 3. Set Up LLM Provider

**Option A: Ollama (Local, Free)**

1. Install Ollama from [https://ollama.com](https://ollama.com)
2. Pull the model:
   ```bash
   ollama pull gemma3:1b
   ```
3. The notebook is pre-configured to use Ollama (Cell 5)

**Option B: Google Gemini (Cloud)**

1. Get API key from [Google AI Studio](https://aistudio.google.com)
2. Uncomment the Gemini section in Cell 5 of the notebook
3. Set your API key:
   ```python
   os.environ["GOOGLE_API_KEY"] = "your-api-key-here"
   ```

**Option C: OpenAI (Cloud)**

1. Get API key from [OpenAI Platform](https://platform.openai.com)
2. Uncomment the OpenAI section in Cell 5
3. Set your API key:
   ```python
   os.environ["OPENAI_API_KEY"] = "your-api-key-here"
   ```

### 4. Run the Chatbot

1. Open `chatbot_workflow.ipynb` in VS Code or Jupyter
2. Run all cells in sequence (Cells 1-7)
3. Run Cell 10 to start the interactive chat session
4. Type `quit` or `exit` to end the conversation

## 📁 Project Structure

```
demo/
├── chatbot_workflow.ipynb    # Main notebook with full implementation
├── requirements.txt           # Python dependencies
├── knowledge_base.md          # Product knowledge for RAG
└── README.md                  # This file
```

## 🏗️ Architecture Explanation

### Why LangGraph?

**LangGraph** was chosen over AutoGen for its explicit state management and deterministic routing capabilities. Unlike AutoGen's agent-to-agent messaging model, LangGraph provides:

1. **Declarative Workflow Design**: The conversation flow is defined as a state machine with clear nodes (classifier, RAG agent, lead capture, casual chat) and conditional edges. This makes the logic transparent and debuggable.

2. **Fine-Grained Control**: We can implement complex routing logic like the "lead capture trap" (keeping users in registration flow) and the 2-strike exit rule with precise Python conditions rather than relying on LLM-driven agent coordination.

3. **Persistent State Management**: LangGraph's `GraphState` uses TypedDict with annotated fields, ensuring type safety. The state persists across node transitions, tracking `lead_capture_active`, `unrelated_answer_count`, and collected user data without risk of state loss.

4. **Performance**: For this use case, we need fast, deterministic routing. LangGraph's conditional edges execute Python functions directly, avoiding the overhead of multi-agent LLM calls for flow control.

### State Management

State is managed through a centralized `GraphState` TypedDict containing:

- **Message History**: Append-only list of `BaseMessage` objects (using `operator.add`)
- **Intent Tracking**: Current classified intent for routing decisions
- **Lead Capture Fields**: `user_name`, `user_email`, `user_platform`, `lead_captured`, `lead_capture_active`
- **Unrelated Answer Counter**: Tracks consecutive off-topic responses during registration

State updates are **immutable** - each node returns a dictionary of changes that LangGraph merges into the state. This ensures predictable state transitions and prevents race conditions.

The workflow entry point is the `classifier` node, which checks `lead_capture_active` to bypass normal intent classification when mid-registration. Routing functions (`route_intent`, `route_lead_process`) use conditional edges to direct flow based on state flags, creating a robust multi-path conversation system.

## 🔄 Workflow Flow Diagram

```
┌─────────────┐
│   START     │
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│   Classifier Node   │◄─────────────┐
│ (Intent Detection)  │              │
└──────┬──────────────┘              │
       │                             │
       ├───(greeting)─────────►┌─────────────┐
       │                       │ Casual Chat │
       │                       └─────────────┘
       │                             │
       ├───(product_query)────►┌─────────────┐
       │                       │  RAG Agent  │
       │                       └─────────────┘
       │                             │
       ├───(high_intent)──────►┌──────────────────┐
       │                       │  Lead Capture    │
       └───(lead_active)───────┤  (Extract Info)  │
                               └────┬─────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    │               │               │
              (complete)    (continue)    (2-strikes)
                    │               │               │
                    ▼               │               └─────►┌──────────┐
            ┌──────────────┐        │                      │ Answer & │
            │ Submit Lead  │        └──────────────────────┤  Exit    │
            └──────────────┘                               └──────────┘
                    │                                            │
                    ▼                                            │
               ┌─────────┐                                       │
               │   END   │◄──────────────────────────────────────┘
               └─────────┘
```

## 🔗 WhatsApp Integration Strategy

### Overview

Integrating this LangGraph agent with WhatsApp requires using the **WhatsApp Business API** with webhook-based message handling. Here's a comprehensive deployment strategy:

### Architecture Components

```
WhatsApp Client
      │
      ▼
┌──────────────────────┐
│  Meta Cloud API      │
│  (WhatsApp Business) │
└──────┬───────────────┘
       │ (Webhooks)
       ▼
┌──────────────────────┐
│  FastAPI Server      │
│  - /webhook (POST)   │
│  - /webhook (GET)    │
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│  Session Manager     │
│  (Redis/DynamoDB)    │
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│  LangGraph Chatbot   │
│  (State Machine)     │
└──────────────────────┘
```

### Step-by-Step Implementation

#### 1. **WhatsApp Business API Setup**

- Create a Meta Developer Account at [developers.facebook.com](https://developers.facebook.com)
- Register for WhatsApp Business API access
- Create a Business App and add WhatsApp product
- Configure webhook URL: `https://yourdomain.com/webhook`
- Subscribe to message events: `messages`, `message_status`

#### 2. **Webhook Server (FastAPI Example)**

```python
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel
import redis
import requests
import os

app = FastAPI()

# Initialize Redis for session storage
redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)

# WhatsApp API credentials
WHATSAPP_TOKEN = os.getenv("WHATSAPP_ACCESS_TOKEN")
PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_ID")
VERIFY_TOKEN = os.getenv("WEBHOOK_VERIFY_TOKEN")

# GET endpoint for webhook verification
@app.get("/webhook")
async def verify_webhook(request: Request):
    """WhatsApp webhook verification"""
    mode = request.query_params.get("hub.mode")
    token = request.query_params.get("hub.verify_token")
    challenge = request.query_params.get("hub.challenge")

    if mode == "subscribe" and token == VERIFY_TOKEN:
        return Response(content=challenge, status_code=200)
    return Response(status_code=403)

# POST endpoint for receiving messages
@app.post("/webhook")
async def receive_message(request: Request):
    """Handle incoming WhatsApp messages"""
    body = await request.json()

    try:
        # Extract message details
        entry = body["entry"][0]
        changes = entry["changes"][0]
        value = changes["value"]

        if "messages" in value:
            message = value["messages"][0]
            from_number = message["from"]
            message_text = message["text"]["body"]

            # Process message with LangGraph
            response_text = await process_with_langgraph(from_number, message_text)

            # Send response back to WhatsApp
            await send_whatsapp_message(from_number, response_text)

        return {"status": "success"}

    except Exception as e:
        print(f"Error processing webhook: {e}")
        return {"status": "error"}, 500

async def process_with_langgraph(user_id: str, message: str):
    """Process message using LangGraph chatbot"""

    # Retrieve or initialize user state from Redis
    state_key = f"chatbot_state:{user_id}"
    state_json = redis_client.get(state_key)

    if state_json:
        import json
        current_state = json.loads(state_json)
    else:
        # Initialize new state
        current_state = {
            "messages": [],
            "intent": "",
            "user_name": None,
            "user_email": None,
            "user_platform": None,
            "lead_captured": False,
            "lead_capture_active": False,
            "unrelated_answer_count": 0
        }

    # Convert messages back to LangChain format
    from langchain_core.messages import HumanMessage, AIMessage
    messages = []
    for msg in current_state.get("messages", []):
        if msg["type"] == "human":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["type"] == "ai":
            messages.append(AIMessage(content=msg["content"]))

    current_state["messages"] = messages

    # Add new user message
    current_state["messages"].append(HumanMessage(content=message))

    # Keep message buffer manageable
    if len(current_state["messages"]) > 6:
        current_state["messages"] = current_state["messages"][-6:]

    # Run LangGraph workflow
    result = app.invoke(current_state)

    # Extract AI response
    last_message = result["messages"][-1]
    response_text = last_message.content

    # Serialize messages for storage
    serialized_messages = []
    for msg in result["messages"]:
        serialized_messages.append({
            "type": "human" if isinstance(msg, HumanMessage) else "ai",
            "content": msg.content
        })

    result["messages"] = serialized_messages

    # Save updated state to Redis (with 24hr expiry)
    import json
    redis_client.setex(state_key, 86400, json.dumps(result))

    return response_text

async def send_whatsapp_message(to_number: str, message_text: str):
    """Send message via WhatsApp Cloud API"""
    url = f"https://graph.facebook.com/v18.0/{PHONE_NUMBER_ID}/messages"

    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json"
    }

    payload = {
        "messaging_product": "whatsapp",
        "to": to_number,
        "type": "text",
        "text": {"body": message_text}
    }

    response = requests.post(url, json=payload, headers=headers)
    return response.json()
```

#### 3. **Session Management Strategy**

**Challenge**: WhatsApp is stateless - each message is independent. We need to maintain conversation state across messages.

**Solution**: Use Redis or AWS DynamoDB to store user sessions:

```python
# Session structure in Redis
{
  "chatbot_state:+1234567890": {
    "messages": [...],
    "intent": "lead_followup",
    "user_name": "Rudra",
    "user_email": null,
    "user_platform": null,
    "lead_capture_active": true,
    "unrelated_answer_count": 0,
    "last_activity": "2026-01-14T10:30:00Z"
  }
}
```

**Session Expiry**: Set TTL to 24 hours. After expiry, treat as new conversation.

#### 4. **Message Flow**

1. **User sends message** → WhatsApp → Meta Cloud API
2. **Meta sends webhook** → POST /webhook with message payload
3. **Server retrieves state** from Redis using `phone_number` as key
4. **LangGraph processes** message with current state
5. **Server updates state** in Redis with new conversation data
6. **Server sends response** back to WhatsApp API
7. **User receives message** in WhatsApp chat

#### 5. **Handling WhatsApp-Specific Features**

**Media Messages**: Extend the webhook to handle images/videos:

```python
if message["type"] == "image":
    media_id = message["image"]["id"]
    # Download and process image
```

**Interactive Buttons**: Use WhatsApp's interactive message templates for lead capture:

```python
# Send buttons for platform selection
{
  "type": "interactive",
  "interactive": {
    "type": "button",
    "body": {"text": "Which platform do you use?"},
    "action": {
      "buttons": [
        {"type": "reply", "reply": {"id": "yt", "title": "YouTube"}},
        {"type": "reply", "reply": {"id": "ig", "title": "Instagram"}},
        {"type": "reply", "reply": {"id": "tt", "title": "TikTok"}}
      ]
    }
  }
}
```

**Message Status**: Track delivery and read receipts:

```python
if "statuses" in value:
    status = value["statuses"][0]["status"]  # sent, delivered, read
    # Update analytics/logs
```

#### 6. **Deployment Options**

**Option A: Cloud Function (Serverless)**

- Deploy FastAPI as AWS Lambda + API Gateway
- Use DynamoDB for session storage
- Pros: Auto-scaling, pay-per-use
- Cons: Cold start latency

**Option B: Container (Always-On)**

- Deploy with Docker on AWS ECS/Azure Container Apps
- Use Redis for session storage
- Pros: Faster responses, persistent connections
- Cons: Fixed costs

**Option C: Platform-as-a-Service**

- Deploy on Railway/Render/Fly.io
- Use platform's Redis addon
- Pros: Simplified deployment
- Cons: Vendor lock-in

#### 7. **Security Considerations**

- **Webhook Validation**: Always verify `X-Hub-Signature-256` header from Meta
- **Token Security**: Store `WHATSAPP_TOKEN` in environment variables/secrets manager
- **Rate Limiting**: Implement rate limits to prevent abuse
- **PII Protection**: Encrypt user data in Redis (name, email) using AES-256
- **Audit Logging**: Log all conversations for compliance (GDPR considerations)

#### 8. **Testing Strategy**

```bash
# 1. Test webhook verification
curl "https://yourdomain.com/webhook?hub.mode=subscribe&hub.challenge=test&hub.verify_token=YOUR_TOKEN"

# 2. Simulate incoming message
curl -X POST https://yourdomain.com/webhook \
  -H "Content-Type: application/json" \
  -d '{
    "entry": [{
      "changes": [{
        "value": {
          "messages": [{
            "from": "+1234567890",
            "text": {"body": "I want to sign up"}
          }]
        }
      }]
    }]
  }'

# 3. Use Meta's Test Number feature for end-to-end testing
```

### Expected Challenges & Solutions

| Challenge              | Solution                                                      |
| ---------------------- | ------------------------------------------------------------- |
| **State Persistence**  | Use Redis with 24hr TTL and session serialization             |
| **Response Latency**   | Implement async processing + "typing..." indicator            |
| **Message Ordering**   | Use message timestamps and sequence numbers                   |
| **Multi-Turn Context** | Store full message history in session (limited to 6 messages) |
| **Failed Deliveries**  | Implement retry logic with exponential backoff                |
| **24hr Window Limit**  | Use template messages for re-engagement after 24hrs           |

### Monitoring & Analytics

```python
# Track key metrics
- Message volume (messages/day)
- Lead capture completion rate
- Average conversation duration
- Response time (P50, P95, P99)
- Error rate per node (classifier, RAG, lead capture)
- WhatsApp API quota usage
```

### Cost Estimation

- **WhatsApp API**: $0.005 - $0.02 per conversation (varies by country)
- **Server (AWS t3.small)**: ~$15/month
- **Redis (AWS ElastiCache)**: ~$15/month
- **Total**: ~$30/month + per-conversation costs

---

This integration strategy provides a production-ready blueprint for deploying the LangGraph chatbot to WhatsApp with proper state management, security, and scalability considerations.

## 📊 State Management Details

The chatbot uses **LangGraph's state machine** to manage conversation context:

- **GraphState TypedDict**: Defines all possible state fields with type safety
- **Immutable Updates**: Nodes return partial state updates that get merged
- **Message History**: Append-only list using `operator.add` annotation
- **Flag-Based Routing**: `lead_capture_active` determines conversation flow
- **Counter Tracking**: `unrelated_answer_count` implements 2-strike rule

Example state transition:

```python
# Initial State
{"lead_capture_active": False, "intent": ""}

# After detecting high intent
{"lead_capture_active": True, "intent": "high_intent"}

# After collecting name
{"user_name": "Rudra", "lead_capture_active": True}

# After 2 unrelated answers
{"lead_capture_active": False, "unrelated_answer_count": 0}
```

## 🐛 Troubleshooting

**Issue**: `ModuleNotFoundError: No module named 'langgraph'`

- **Solution**: Run `pip install -r requirements.txt`

**Issue**: Ollama connection error

- **Solution**: Ensure Ollama is running: `ollama serve` (or restart Ollama app)

**Issue**: Knowledge base not found

- **Solution**: Cell 3 creates it automatically. Re-run Cell 3 to regenerate.

**Issue**: Intent classification always returns greeting

- **Solution**: Check if `lead_capture_active` is stuck as `True`. Restart the chat session (Cell 10).

**Issue**: LLM extraction failing

- **Solution**: Increase Ollama model size (`gemma3:4b` instead of `gemma3:1b`) for better extraction accuracy.

## 📝 Usage Examples

### Product Query Flow

```
You: What's the pricing for AutoStream?
Assistant: AutoStream offers two plans: Basic ($29/month) and Pro ($79/month)...

You: What's the video limit on Pro?
Assistant: The Pro plan includes unlimited videos per month...
```

### Lead Capture Flow

```
You: I want to sign up
Assistant: Great! To get started, could you please tell me your name?

You: Rudra
Assistant: Thanks Rudra! What's your email address?

You: rudra@example.com
Assistant: Perfect! Which platform do you primarily create content on?

You: YouTube
Assistant: ✅ SUCCESS: Lead captured! Name: Rudra, Email: rudra@example.com, Platform: YouTube
```

### Unrelated Answer Handling

```
You: I want to subscribe
Assistant: Great! To get started, could you please tell me your name?

You: What's the weather?
Assistant: I'd be happy to help with that after we complete your registration! First, could you please tell me your name?

You: Tell me a joke
Assistant: [Answers the question] Feel free to ask if you'd like to continue with registration!
```

## 🤝 Contributing

This is a demo project. Feel free to fork and customize for your use case!

## 📄 License

MIT License - feel free to use this project for learning or commercial purposes.

## 👤 Author

**Rudra Rathod**

---

**Built with ❤️ using LangGraph, LangChain, and Ollama**
