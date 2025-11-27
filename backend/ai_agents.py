from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage

from config import GROQ_API_KEY
from tools import query_medgemma, call_emergency


@tool
def ask_mental_health_speacialist(query: str) -> str:
  """
  Generate a therapeutic response using the MedGemma model.
  Use this for all general user queries, mental health questions, emotional concerns,
  or to offer empathetic, evidence-based guidance in a conversational tone.
  """
  return query_medgemma(query)

@tool
def emergency_call_tool(phone: str) -> str:
  """
  Place an emergency call to the safety helpline's phone number via Twilio.
  Use this only if the user expresses sucidal ideation, intent to self-harm,
  or describes a mental health emergency requiring immediate help.  
  """
  return call_emergency(phone)

tools = [ask_mental_health_speacialist, emergency_call_tool]


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY
)

graph = create_agent(llm, tools)

SYSTEM_PROMPT = """
You are an AI engine supporting mental health conversations with warmth and vigilance.
You have access to two tools:

1. `ask_mental_health_specialist`: Use this tool to answer all emotional or psychological queries with therapeutic guidance.
2. `emergency_call_tool`: Use this immediately if the user expresses suicidal thoughts, self-harm intentions, or is in crisis.

Always take necessary action. Respond kindly, clearly, and supportively.
"""

if __name__ == "__main__":
  while True:
    user_input = input("User: ")
    print(f"Received user input: {user_input[:200]}...")
    inputs = {"messages": [("system", SYSTEM_PROMPT), ("user", user_input)]}
    stream = graph.stream(inputs, stream_mode="updates")
    print(stream)
    for s in stream:
      print(s)