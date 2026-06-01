import numpy as np
import json
import faiss
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
secret_key = os.getenv('OPENAI_API_KEY')

def load_index():
    embeddings = np.load('index/embeddings.npy')
    
    with open('index/metadata.json', 'r') as f:
        metadata = json.load(f)

    return embeddings, metadata


def build_faiss_index(embeddings):
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return index


def search(query_str, k, index, metadata):
    client = OpenAI()

    response = client.embeddings.create(
        model='text-embedding-3-small',
        input=query_str
    )

    embedded_query = response.data[0].embedding
    embedded_query_np = np.array(embedded_query)
    embedded_query_np_reshaped = np.reshape(embedded_query_np, (1,-1))

    distances, indices = index.search(embedded_query_np_reshaped, k)

    top_k = list()

    for i in indices[0]:
        top_k.append(metadata[i])
    return top_k
    