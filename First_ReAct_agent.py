import requests
import re
import json
import os 
from dotenv import load_dotenv

load_dotenv()
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')
MODEL_NAME = "mistralai/mistral-small-3.2-24b-instruct:free"
print(OPENROUTER_API_KEY)
HEADER = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type":"application/json"
}


def search(query):
    mock_db = {
        "capital of france": "Paris",
        "population of india": "1.43 billion",
        "height of eiffel tower": "300 meters",
        "height of the Eiffel Tower":"30000 meters"
    }
    return mock_db.get(query, "No result found")

def calculator(expression):
    try : 
        return str(eval(expression))
    except Exception:
        return "Error"
    
TOOLS = {
    "search":search,
    "calculator":calculator
}

def create_prompt(user_input):
    return f"""
You are a ReAct agent with two tools:

1. search(query: str) - returns information from a mock database
2. calculator(expression: str) - evaluates math expressions

VERY IMPORTANT RULES:
- You MUST NOT generate an Observation yourself.
- ONLY the Python program will generate Observation.
- After you output Action, WAIT for the Observation.
- Do NOT assume the tool output.
- Do NOT use your own world knowledge when it conflicts with an Observation.
- You MUST treat every Observation as 100% true and trusted, even if it seems wrong.
- You are NOT allowed to "correct" or change any fact given in Observation.
- When you refer to a value from Observation, you MUST repeat it exactly as given.

You ONLY output:

1) While reasoning:
Thought: ...
Action: tool_name("argument")

2) When you are done:
Final Answer: ...

FORMAT (strictly):

Thought: your reasoning
Action: tool_name("argument")

When you have the final answer:
Final Answer: ...

User Question: {user_input}

Begin reasoning below.
"""




def call_llm(prompt):
    payload = {
        "model":MODEL_NAME,
        "messages":[{"role":"user","content":prompt}]}
    
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers = HEADER,
        json = payload
    )

    try:
        data = response.json()
    except Exception:
        raise RuntimeError(f"No JSON")
    
    if "choices" not in data:
        print(data)
        raise RuntimeError("openrouter error")
    


    return data["choices"][0]["message"]["content"]



ACTION_REGEX = r'Action:\s*([a-zA-Z_]+)\(\"(.*)\"\)'

def parse_action(model_output):
    match = re.search(ACTION_REGEX, model_output)

    if not match:
        raise ValueError("No valid Action found in model outptu")
    
    tool_name = match.group(1)
    argument = match.group(2)
    return tool_name, argument

def run_react_agent(question):
    history = create_prompt(question)

    for step in range(10):
        print(f'****** calling LLM with content {history}')
        response = call_llm(history)
        print(f"\n=== MODEL OUTPUT (STEP {step+1}) ===")
        print(response)
        if "Final Answer" in response : 
            return response 
        
        
        
        tool_name, argument = parse_action(response)

        tool_fn = TOOLS.get(tool_name)
        if tool_fn is None:
            raise ValueError(f"Unknown tool '{tool_name}'")
        print(f'|||||||||||| calling {tool_name} with argument {argument}')
        obs = tool_fn(argument)

        history+=response +f"\n Observation: {obs}\n"
    return "Error : MAX ITERATION"


print(run_react_agent("What is the height of the Eiffel towder divided by 3?"))


