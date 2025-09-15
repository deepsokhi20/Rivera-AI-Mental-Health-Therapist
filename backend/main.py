#Step1: Setup FastAPI backend
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from ai_agent import graph, SYSTEM_PROMPT, parse_response
from tools import call_emergency

app = FastAPI()

#Step2: Receive and validate request from Frontend
class Query(BaseModel):
    message: str


@app.post("/ask")
async def ask(query: Query):
    #AI Agent
    #response= ai_agent(query)
    inputs= {"messages": [("system", SYSTEM_PROMPT), ("user",query.message)]}
    stream= graph.stream(inputs, stream_mode="updates")
    tool_called_name, final_response = parse_response(stream)

    
    if tool_called_name == "emergency_call_tool":
        call_emergency()
    #Step3: Send Response to the frontend
    return {"response": final_response,
            "tool_called":tool_called_name or "None"}

if __name__=="__main__":
    uvicorn.run("main:app", host="0.0.0.0", port= 8000, reload=True)

