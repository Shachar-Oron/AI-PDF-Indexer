from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from src.query.query_router import QueryRouter 

app = FastAPI(title="Sqope AI PDF QnA Engine")

# Pydantic schema for the request body
class QueryRequest(BaseModel):
    question: str

# Initialize the QueryRouter outside the request handler
# The router will contain the Langchain logic for all three types.
try:
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError("DATABASE_URL environment variable is missing.")
    
    # Initialize the core query logic
    query_router = QueryRouter(db_url=db_url)
    
except Exception as e:
    # A failure to initialize the router means the app cannot function
    print(f"FATAL: Could not initialize Query Router: {e}")
    query_router = None # Set to None to handle errors on endpoint

@app.get("/")
def read_root():
    return {"status": "Service Running", "message": "Ready to handle queries."}

# The Unified Endpoint for all three question types
@app.post("/api/v1/query")
async def handle_query(request: QueryRequest):
    if query_router is None:
        raise HTTPException(status_code=503, detail="Service not initialized. Check database connection.")
        
    try:
        # The router handles the complex logic of identifying the question type 
        # (Textual, Analytical, or Hybrid) and executing the correct Langchain chain.
        response = query_router.process_query(request.question)
        
        return {
            "query": request.question,
            "answer": response['answer'],
            "type_used": response['query_type'] # Optional: Helps with debugging
        }
        
    except Exception as e:
        # Generic error handling for query processing
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")