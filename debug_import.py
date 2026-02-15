import langchain
import os
print(f"Path: {langchain.__path__}")
try:
    import langchain.chains
    print("langchain.chains exists")
except ImportError as e:
    print(f"ImportError: {e}")
    # List files in langchain dir
    d = langchain.__path__[0]
    print(f"Listing {d}:")
    for f in os.listdir(d):
        print(f)
