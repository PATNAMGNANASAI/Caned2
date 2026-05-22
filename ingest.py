# ingest.py
import os
from LlamaIndexManager1 import clsLlamaIndexManager

def ingest_file(filename: str):
    manager = clsLlamaIndexManager.get_instance()
    success = manager.run_ingest(filename)
    if success:
        print(f"✅ {filename} is now in the Vector Database.")

if __name__ == "__main__":
    # Change this to the name of the file you dropped in the ./data folder
    TARGET_FILE = "sample_knowledge.pdf" 
    ingest_file(TARGET_FILE)