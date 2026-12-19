"""Corpus catalogue: public-domain texts from Project Gutenberg.

Every work listed here is in the public domain in the United States and is
distributed by Project Gutenberg. See README.md for the licence note.
"""

BOOKS = [
    {"id": 1342, "slug": "pride-and-prejudice", "title": "Pride and Prejudice",
     "author": "Jane Austen", "year": 1813},
    {"id": 11, "slug": "alice-in-wonderland", "title": "Alice's Adventures in Wonderland",
     "author": "Lewis Carroll", "year": 1865},
    {"id": 1228, "slug": "origin-of-species", "title": "On the Origin of Species",
     "author": "Charles Darwin", "year": 1859},
    {"id": 84, "slug": "frankenstein", "title": "Frankenstein",
     "author": "Mary Shelley", "year": 1818},
    {"id": 98, "slug": "tale-of-two-cities", "title": "A Tale of Two Cities",
     "author": "Charles Dickens", "year": 1859},
    {"id": 1661, "slug": "sherlock-holmes", "title": "The Adventures of Sherlock Holmes",
     "author": "Arthur Conan Doyle", "year": 1892},
    {"id": 35, "slug": "time-machine", "title": "The Time Machine",
     "author": "H. G. Wells", "year": 1895},
    {"id": 2680, "slug": "meditations", "title": "Meditations",
     "author": "Marcus Aurelius", "year": 180},
]


def book_url(book: dict) -> str:
    """Canonical plain-text URL for a Project Gutenberg ebook."""
    return f"https://www.gutenberg.org/cache/epub/{book['id']}/pg{book['id']}.txt"
