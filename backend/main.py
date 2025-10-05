from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agent import agent
import uvicorn

app = FastAPI(title="Agentic RAG API")

# Configure CORS
app.add_middleware(
  CORSMiddleware,
  allow_origins=["http://localhost:3000"],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

class QueryRequest(BaseModel):
  query: str

class QueryResponse(BaseModel):
  answer: str
  sources: list[str]

@app.get("/")
def root():
  return {"message": "Agentic RAG API is running"}

@app.post("/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):
  """Chat endpoint for querying the agent"""
  try:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    result = agent.query(request.query)
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"]
    )
  except Exception as e:
    raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
  uvicorn.run(app, host="0.0.0.0", port=8000)