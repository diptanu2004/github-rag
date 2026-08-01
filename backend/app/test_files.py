from .services.vector_store_service import get_collection

def debug_indexed_files(repo_id):
    collection = get_collection(repo_id)

    data = collection.get(
        include=["metadatas"],
        limit=10000   # large enough to cover all chunks
    )

    filenames = set()

    for meta in data["metadatas"]:
        if meta and "filename" in meta:
            filenames.add(meta["filename"])

    print("\n📂 Indexed files:")
    for f in sorted(filenames):
        print(f)


debug_indexed_files("67302404a7")