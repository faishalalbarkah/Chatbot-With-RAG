import mysql.connector
import json
import ollama

from sentence_transformers import SentenceTransformer

OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODEL = "deepseek-r1:latest"

llm_agent = ollama.Client(host=OLLAMA_HOST)
# embedder = SentenceTransformer('BAAI/bge-m3')
embedder = SentenceTransformer('all-MiniLM-L6-v2')


db = mysql.connector.connect(
  host = "gateway01.ap-northeast-1.prod.aws.tidbcloud.com",
  port = 4000,
  user = "4NZn257FBbgFDbD.root",
  password = "9z0e2YAFZNC1SMCn",
  database = "RAG",
  ssl_ca = "./certs/isrgrootx1.pem",
  ssl_verify_cert = True,
  ssl_verify_identity = True
)

def search_document(database,query,k_top=5):
    results = []

    query_embedding_list = embedder.encode(query).tolist()
    query_embedding_str = json.dumps(query_embedding_list)

    sql_query = f"""
        SELECT text, vec_cosine_distance(embedding, %s) AS distance
        FROM documents
        ORDER BY distance ASC
        LIMIT {k_top}
    """
    curr = database.cursor()
    curr.execute(sql_query, (query_embedding_str,))
    search_results = curr.fetchall()
    curr.close()
    # print(search_results)
    # return search_results
    for result in search_results:
        text,distance = result
        results.append({
            "text": text,
            "distance": distance
        })

    return results
# def search_document(database, query, k_top=5):
#     return [
#         {
#             "text": "Ini dokumen test",
#             "distance": 0
#         }
#     ]


def response_query(database,query):
    retrieved_doc = search_document(database,query)
   
    context = "\n".join([doc['text'] for doc in retrieved_doc])
    prompt = f"Answer the question based on the following context:\n{context}\n\nQuestion: {query}\nAnswer:"
    response = llm_agent.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}])
    # return retrieved_doc
    # print(response)
    return response['message']['content']

if __name__ == "__main__":
    print("Chabot Dimulai")
    while True:
        query_text = input("prompt: ")

        if query_text.lower() in ["exit", "quit", "q"]:
            print("Chabot Dimatikan")
            break

        response = response_query(database=db, query=query_text)
        # print(f"Chabot: {response}")
print("Chabot Selesai")