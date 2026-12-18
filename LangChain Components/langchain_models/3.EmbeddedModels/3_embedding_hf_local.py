from langchain_huggingface import HuggingFaceEmbeddings

# 384 dimensional vector
embedding = HuggingFaceEmbeddings(
    model_name = 'sentence-transformers/all-MiniLM-L6-v2'
)

text = "Islamabad is the Capital of Pakistan."

vector = embedding.embed_query(text)

print(vector)