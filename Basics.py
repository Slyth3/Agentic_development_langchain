from langchain_core.prompts import PromptTemplate
from langchain_openai import AzureChatOpenAI
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

llm = AzureChatOpenAI(   
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"), 
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_deployment="gpt-4.1",
    api_version="2024-12-01-preview",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

# Prompt Template
prompt = PromptTemplate.from_template("What is the capital of {city} and {number} reasons to travel there ")

# LCEL Chain (Langchain Expression Language)
chain  = prompt | llm

# Run LLM with input variables
response = chain.invoke(input = {"city" : "Spain", "number": 3})

# Print response and metadata
print(response.content)
print("Token_usage ",response.response_metadata['token_usage'])
print("Model_name",response.response_metadata['model_name'])
print("Raw Text",response.text)