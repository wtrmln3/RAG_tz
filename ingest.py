import pymupdf
import os
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import json


load_dotenv()
secret_key = os.getenv('OPENAI_API_KEY')


def parse_pdf(file_path):
    doc = pymupdf.open(file_path)
    content = dict()
    for i, page in enumerate(doc, start=1):
        content[i] = page.get_text()
    return content


def load_all_pdfs(dir):
    files = os.listdir(dir)
    data = dict()
    for f in files:
        try:
            if f.endswith('.pdf'):
                path = os.path.join(dir, f)
                data[f] = parse_pdf(path)
        except Exception as e:
            print(f'an exception occured{e}')
    return data



def chunk_text(txt, chunk_size, overlap):
    decoded = list()
    enc = tiktoken.encoding_for_model('text-embedding-3-small')
    tokens = enc.encode(txt)
    for i in range(0, len(tokens), (chunk_size-overlap)):
        decoded.append(enc.decode(tokens[i:i+chunk_size]))
    return decoded


def build_chunks(data):
    chunks = list()
    for f_name, pgs in data.items(): 
        for page, txt in pgs.items():
            temp = chunk_text(txt, 500, 150)

            for i, chunk in enumerate(temp):
                metadata={
                    'chunk_id': f'{f_name}_p{page}_c{i}',
                    'source': f_name,
                    'page': page,
                    'text': chunk}
                chunks.append(metadata)
    return chunks



def embed_chunks(chunks):
    client = OpenAI()

    for chunk in chunks:
        try:
            response = client.embeddings.create(
                model = 'text-embedding-3-small',
                input=chunk['text']
            )
            chunk['embedded_text'] = response.data[0].embedding
        except Exception as e:
            print(f'an exception occured{e}')
    return chunks

def save_chunks(chunks):
    embeddings = list()
    metadata = list()
    for ch in chunks:
        embeddings.append(ch['embedded_text'])
        metadata.append({k : v for k,v in ch.items() if k!='embedded_text'})

    embeddings_np = np.array(embeddings)

    os.makedirs('index/', exist_ok=True)
    np.save('index/embeddings.npy', embeddings_np)

    json_metadata = json.dumps(metadata)
    with open('index/metadata.json', 'w') as f:
        f.write(json_metadata)


def main():
    data = load_all_pdfs('sim_to_real_papers')
    chunks = build_chunks(data)
    ch = embed_chunks(chunks)
    save_chunks(ch)


if __name__ == "__main__":
    main()