import json
import os
import pandas as pd
import mysql.connector
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer

# Load environment variables from db.env file
load_dotenv('db.env')

# membuat instance untuk embedding model
# embedder = SentenceTransformer('BAAI/bge-m3')
embedder = SentenceTransformer('all-MiniLM-L6-v2')

db = mysql.connector.connect(
    host=os.getenv("TIDB_HOST"),
    port=int(os.getenv("TIDB_PORT", 4000)),
    user=os.getenv("TIDB_USER"),
    password=os.getenv("TIDB_PASSWORD"),
    database=os.getenv("TIDB_DATABASE"),
    ssl_ca=os.getenv("TIDB_SSL_CA"),
    ssl_verify_cert=True,
    ssl_verify_identity=True
)

curr = db.cursor()

# baca data Knowledge Base dari file JSON
df = pd.read_csv('data_knowledge.csv')

for index, row in df.iterrows():
    text = str(row['question']) + " " + str(row['answer'])

    try:
        embedding_list = embedder.encode(text).tolist()
        embedding_str = json.dumps(embedding_list)

        sql_query = """
        INSERT INTO documents (text, embedding)
        VALUES ( %s, %s)
        """ 

        curr.execute(sql_query, (text, embedding_str))
        print(f"data index-{index} berhasil ditambah")
    except Exception as e:
        print(f"data index-{index} error: {e}")
        print(f"data index-{index} gagal ditambah")

db.commit()
curr.close()
print("Selesai menambahkan data ke database")