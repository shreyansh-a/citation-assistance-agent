from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY")
MODEL_NAME      = os.getenv("MODEL_NAME", "gpt-4o-mini")
TOP_K           = int(os.getenv("TOP_K", 20))
TOP_N           = int(os.getenv("TOP_N", 10))
RECORDS_PATH    = os.getenv("RECORDS_PATH", "records_embedded.json")
DB_PATH         = os.getenv("DB_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "bib_references")