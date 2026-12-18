from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model='gpt-6-luna', temperature=1.8, max_completion_tokens=20)

result = model.invoke("suggest me 5 Pakistani male names")

print(result.content)