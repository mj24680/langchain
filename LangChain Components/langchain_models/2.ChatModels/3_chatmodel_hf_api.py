from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id= 'microsoft/phi-4',
    task= 'text-generation',
    provider= "auto"
)

model = ChatHuggingFace(llm= llm)

result = model.invoke("Who is the president of Pakistan?")

print(result.content)