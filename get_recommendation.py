import re
from graph import get_all_genres, get_all_titles, get_book_recommendations, genre_recommendation  # Tambahkan fungsi rekomendasi

# Ambil semua genre dari Neo4j
GENRES = get_all_genres()
TITLES = get_all_titles()

def extract_genre_nlp(user_input):
    if isinstance(user_input, list):  # Jika input adalah list
        user_input = " ".join(user_input)  # Gabungkan list menjadi string
    
    user_input = user_input.lower()
    for genre in GENRES:
        if re.search(rf"\b{genre.lower()}\b", user_input):
            return genre  # Mengembalikan genre yang cocok
    

def recommend_books_by_genre(user_input):
    """Mengekstrak genre dan memberikan rekomendasi buku"""
    genre = extract_genre_nlp(user_input)
    if genre:
        books = get_book_recommendations(genre)
        if books:
            return f"{', '.join(books)}"
        else:
            return f"Maaf, tidak ada buku yang ditemukan untuk genre {genre}."

def extract_title_nlp(user_input):
    """if isinstance(user_input, list):  # Jika input adalah list
        user_input = " ".join(user_input)  # Gabungkan list menjadi string
    """
    user_input = user_input.lower()
    for title in TITLES:
        if re.search(rf"\b{title.lower()}\b", user_input):
            return title  # Mengembalikan genre yang cocok

def recommend_books_by_title(user_input):
    """Mengekstrak genre dan memberikan rekomendasi buku"""
    title = extract_title_nlp(user_input)
    if title:
        books = genre_recommendation(title)
    
        if books:
            books = [book[0] if isinstance(book, tuple) else book for book in books]
            return f"{', '.join(books)}"
        else:
            return f"Maaf, tidak ada buku yang ditemukan"
