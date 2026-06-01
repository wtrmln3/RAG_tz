from openai import OpenAI
from retriever import load_index

client = OpenAI()

embeddings, metadata = load_index()

tools = [
    {
        "type": "function",
        "name": "search_documents",
        "description": "Semantic search. Searches and returns top k words with closest meaning.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_str": {
                    "type": "string",
                    "description": "User's query.",
                },
                "k": {
                    "type": "integer",
                    "description": "k closest matches"
                }
            },
            "required": ["query_str", "k"],
        }
    },

    {
        "type": "function",
        "name": "get_chunk_neighbors",
        "description": "Gets two closes neighbor chunks.",
        "parameters": {
            "type": "object",
            "properties": {
                "chunk_id": {
                    "type": "string",
                    "description": "ID of the chunk."
                }
            },
            "required": ["chunk_id"],
        }
    },

    {
        "type": "function",
        "name": "filter_by_source",
        "description": "Filters by filename and returns its chunk",
        "parameters": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Filename"
                }
            },
            "required": ["source"],
        },
    }
]


def get_chunk_neighbours(chunk_id):
    for i, chunk in enumerate(metadata):
        if chunk['chunk_id'] == chunk_id:
            if i != 0 and i != len(metadata)-1:
                n1 = metadata[i+1]
                n2 = metadata[i-1]
    
                return n1, n2
    return None


def filter_by_source(source):
    matches = list()
    for i, chunk in enumerate(metadata):
        if chunk['source'] == source:
            matches.append(chunk)

    return matches