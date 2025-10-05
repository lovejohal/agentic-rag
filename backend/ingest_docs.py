import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeEmbeddings
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

def ingest_documents():
  """Load, chunk, generate embeddings, and store in Pinecone"""

  print("Loading documents...")
  loader = DirectoryLoader("docs/", glob="**/*.txt", loader_cls=TextLoader)
  documents = loader.load()
  print(f"Loaded {len(documents)} documents")

  print("Splitting documents into chunks...")
  text_splitter = RecursiveCharacterTextSplitter(
      chunk_size=500,
      chunk_overlap=50,
      length_function=len
  )
  chunks = text_splitter.split_documents(documents)
  print(f"Created {len(chunks)} chunks")

  print("Initializing Pinecone client")
  pinecone_api_key = os.environ.get("PINECONE_API_KEY")
  pinecone_env = os.environ.get("PINECONE_ENVIRONMENT", "us-east-1-aws")
  pinecone_index_name = os.environ.get("PINECONE_INDEX_NAME", "rag-memory")
  model_name = "multilingual-e5-large"

  # Create Pinecone instance
  pc = Pinecone(api_key=pinecone_api_key)

  # Create index if it doesn't exist
  if not pc.has_index(pinecone_index_name):
      pc.create_index_for_model(
          name=pinecone_index_name,
          cloud="aws",
          region=pinecone_env,
          embed={
              "model":model_name,
              "field_map":{"text": "chunk_text"}
          })
      print(f"Created Pinecone index: {pinecone_index_name}")
  
  else:
      print(f"Index {pinecone_index_name} already exists")

  # Connect to the index
  index = pc.Index(pinecone_index_name)

  print("Generating embeddings")
  embeddings = PineconeEmbeddings(
      model=model_name,
      pinecone_api_key=pinecone_api_key
  )

  print("Upserting chunks into Pinecone index")
  vectors = embeddings.embed_documents([doc.page_content for doc in chunks])

  upsert_data = [
      {"id": str(i), "values": vec, "metadata": {"text": chunks[i].page_content}}
      for i, vec in enumerate(vectors)
  ]
  index.upsert(upsert_data)

  print("Documents successfully embedded and stored in Pinecone!")

if __name__ == "__main__":
  ingest_documents()