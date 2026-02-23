from rembg import remove

def remove_background(file_bytes: bytes) -> bytes:
    """Supprime le fond d'une image et retourne les bytes PNG"""
    return remove(file_bytes)
