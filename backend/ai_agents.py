from langchain.agents import tool
from tools import query_medgemma


@tool
def ask_mental_health_speacialist(query: str) -> str:
  """
  Generate a therapeutic response using the MedGemma model.
  Use this for all general user queries, mental health questions, emotional concerns,
  or to offer empathetic, evidence-based guidance in a conversational tone.
  """
  return query_medgemma(query)