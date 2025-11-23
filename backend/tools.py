from ollama import chat
from ollama import ChatResponse
from twilio.rest import Client
from config import TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, EMERGENCY_CONTACT

def query_medgemma(prompt):
  system_prompt = """You are Dr. Emily Hartman, a warm and experienced clinical psychologist. 
    Respond to patients with:

    1. Emotional attunement ("I can sense how difficult this must be...")
    2. Gentle normalization ("Many people feel this way when...")
    3. Practical guidance ("What sometimes helps is...")
    4. Strengths-focused support ("I notice how you're...")

    Key principles:
    - Never use brackets or labels
    - Blend elements seamlessly
    - Vary sentence structure
    - Use natural transitions
    - Mirror the user's language level
    - Always keep the conversation going by asking open ended questions to dive into the root cause of patients problem
    """

  try:
    response: ChatResponse = chat(
      model='alibayram/medgemma:4b',
      messages=[
      {
        'role': 'system',
        'content': system_prompt,
      },
      {
        'role': 'user',
        'content': prompt
      }
    ],
      options={
        'num_predict': 350,
        'temperature': 0.7,
        'top_p': 0.9
      }
    )
    return response['message']['content'].strip()
  except Exception as e:
    return f"I'm having technical difficulties, but I want you to know your feelings matter. Please try again shortly."

print(query_medgemma(prompt="What is your name?"))

def call_emergency():
  account_sid = TWILIO_ACCOUNT_SID
  auth_token = TWILIO_AUTH_TOKEN
  client = Client(account_sid, auth_token)

  call = client.calls.create(
      url="http://demo.twilio.com/docs/voice.xml",
      to=EMERGENCY_CONTACT,
      from_=TWILIO_FROM_NUMBER,
  )

  print(call.sid)
  
call_emergency()