from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


load_dotenv()

embedding = OpenAIEmbeddings(
    model= 'text-embedding-3-large', dimensions=300
)

document = [
"Artificial intelligence is transforming the way humans interact with technology.",
"Machine learning allows computers to learn from data without explicit programming.",
"Python is a popular programming language used for data science.",
"Regular physical exercise improves mental and physical health.",
"A balanced diet helps maintain a healthy lifestyle.",
"Solar energy is a renewable source of electricity.",
"Climate change is causing an increase in global temperatures.",
"Online education provides students with flexible learning opportunities.",
"Cybersecurity protects computer systems from unauthorized access.",
"Natural language processing enables computers to understand human language."
]

# query 1: how can machines understand human language?
# query 2: how does eating nutritious food contribute to good health?
# query 3: what are the advantages of studing through digital platforms?

query = 'how can machines understand human language?'

doc_embeddings = embedding.embed_documents(document)

query_embedding = embedding.embed_query(query)

# print(doc_embeddings)

sim_score = cosine_similarity([query_embedding], doc_embeddings)[0] # both must be 2D list in fucntion

index, sim_score = sorted(list(enumerate(sim_score)), key= lambda x:x[1])[-1]

print(query)
print(document[index])
print("similarity score is", sim_score)