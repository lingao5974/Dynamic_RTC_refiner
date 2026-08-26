import os
import shutil

def clean_pycache(root_dir: str = "."):
    count = 0
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if "__pycache__" in dirnames:
            cache_path = os.path.join(dirpath, "__pycache__")
            shutil.rmtree(cache_path)
            print(f"Deleted: {cache_path}")
            count += 1
    print(f"\nDone, removed {count} __pycache__ folders")

if __name__ == "__main__":
    clean_pycache()