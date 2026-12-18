from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(
    model= 'text-embedding-3-small', dimensions=32
)

document = [
    "Artificial intelligence is transforming the world.",
    "Machine learning enables computers to learn from data.",
    "AI is changing the way humans live and work.",
    "Football is a popular sport around the world.",
    "Cricket is widely played in Pakistan."
]

result = embedding.embed_documents(document)

print(result)