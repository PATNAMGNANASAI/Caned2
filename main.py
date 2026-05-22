# main.py
import os
import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import autogen

from LlamaIndexManager1 import clsLlamaIndexManager
from prompts import AUTOGEN_SYSTEM_MESSAGE

load_dotenv()

app = FastAPI(title="Genesis Knowledge API")

llm_config = {
    "config_list": [{"model": "gpt-4o", "api_key": os.getenv("OPENAI_API_KEY")}],
    "temperature": 0.0 
}

# --- TOOL ---
def search_global_documents(query: str) -> str:
    manager = clsLlamaIndexManager.get_instance()
    engine = manager.get_ai_query_engine()
    
    response = engine.query(query)
    source_files = list(set([node.metadata.get("filename") for node in response.source_nodes]))
    sources_str = ", ".join(source_files) if source_files else "No specific files linked."
    
    return f"Context: {str(response)}\n\nSources used: {sources_str}"

# --- AGENTS ---
document_expert = autogen.AssistantAgent(
    name="DocumentExpert",
    system_message=AUTOGEN_SYSTEM_MESSAGE,
    llm_config=llm_config,
)

user_proxy = autogen.UserProxyAgent(
    name="UserProxy",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=2,
    code_execution_config=False,
)

autogen.agentchat.register_function(
    search_global_documents,
    caller=document_expert,
    executor=user_proxy,
    name="search_global_documents",
    description="Searches the global knowledge base for data based on the user query."
)

# --- MODELS ---
class QueryRequest(BaseModel):
    query: str  # Notice: No project_name required anymore!

# --- ENDPOINTS ---
@app.post("/api/search/simple")
async def simple_search(request: QueryRequest):
    try:
        manager = clsLlamaIndexManager.get_instance()
        # Run async to prevent blocking FastAPI
        documents = await asyncio.to_thread(manager.simple_document_search, request.query)
        return {
            "type": "simple",
            "query": request.query,
            "documents_found": documents
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search/ai")
async def ai_search(request: QueryRequest):
    try:
        def run_chat():
            return user_proxy.initiate_chat(
                document_expert,
                message=f"Please analyze the database for this query: '{request.query}'. Provide summary, steps, and source links.",
                summary_method="last_msg"
            )
        
        # Run AutoGen in a thread so it doesn't freeze the FastAPI server
        chat_result = await asyncio.to_thread(run_chat)
        
        return {
            "type": "ai",
            "query": request.query,
            "ai_response": chat_result.summary
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)