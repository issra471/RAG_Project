import pkgutil
import sys
import importlib

packages = ['langchain', 'langchain_community', 'langchain_core', 'langchain_classic', 'langchain_groq']

print("Searching for create_retrieval_chain...")

found = False

def search_module(module_name):
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return

    if hasattr(mod, 'create_retrieval_chain'):
        print(f"FOUND: {module_name}.create_retrieval_chain")
        global found
        found = True
    
    if hasattr(mod, '__path__'):
        for _, submod_name, _ in pkgutil.iter_modules(mod.__path__):
            full_name = module_name + "." + submod_name
            try:
                submod = importlib.import_module(full_name)
                if hasattr(submod, 'create_retrieval_chain'):
                    print(f"FOUND: {full_name}.create_retrieval_chain")
                    found = True
            except Exception:
                pass

for pkg in packages:
    try:
        search_module(pkg)
    except ImportError:
        print(f"Package {pkg} not found.")

if not found:
    print("NOT FOUND in top-level modules. Checking recursively (limited depth)...")
    # A bit deeper search if needed, but let's start with this.
    try:
        import langchain.chains
        if hasattr(langchain.chains, 'create_retrieval_chain'):
             print("FOUND: langchain.chains.create_retrieval_chain")
    except ImportError:
        pass
    
    try:
        from langchain.chains import retrieval
        if hasattr(retrieval, 'create_retrieval_chain'):
             print("FOUND: langchain.chains.retrieval.create_retrieval_chain")
    except ImportError:
        pass

