from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# Agent runs on Groq; its requests are small enough for the free-tier 8k tokens/min.
# The eval judge runs on Gemini instead (see evaluations/model.py).
model = ChatGroq(model="openai/gpt-oss-120b")

# from langchain_google_genai import ChatGoogleGenerativeAI
# model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
