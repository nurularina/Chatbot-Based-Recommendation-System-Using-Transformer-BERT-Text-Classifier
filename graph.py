from neo4j import GraphDatabase

#koneksi neo4j
URI = "neo4j+s://c13b1cc6.databases.neo4j.io"  
USERNAME = "neo4j"
PASSWORD = "RE9TwQtJ5RYv9PQ10nFeQnDoPBgliGK3tZtSfb_Bdp0"


def get_all_books():
    driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))
    with driver.session() as session:
        result = session.run("MATCH (b:Book) RETURN b.title AS title, b.pages AS num_pages")
        for record in result:
            print(f"Title: {record['title']}, Num_Pages: {record['num_pages']}")

get_all_books()

def genre_recommendation(title):
    driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))
    query = """
    MATCH (b:Book {title: $title})-[:HAS_CATEGORY]->(g:Genre)<-[:HAS_CATEGORY]-(rec:Book) 
    WHERE NOT b.title = rec.title 
    RETURN DISTINCT rec.title AS title, rec.pages AS num_pages
    """
    with driver.session() as session:
        result = session.run(query, title=title)
        return [(record["title"], record["num_pages"]) for record in result]


def get_book_recommendations(genre):
    driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))
    query = """
    MATCH (b:Book)-[:HAS_CATEGORY]->(g:Genre {category: $genre})
    RETURN b.title 
    """
    with driver.session() as session:
        result = session.run(query, genre=genre)
        return [record["b.title"] for record in result]

def get_all_genres():
    driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))
    query = """
    MATCH (g:Genre)
    RETURN g.category AS genre
    """
    with driver.session() as session:
        result = session.run(query)
        return [record["genre"] for record in result]

def get_all_titles():
    driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))
    query = """
    MATCH (b:Book)
    RETURN b.title AS title
    """
    with driver.session() as session:
        result = session.run(query)
        return [record["title"] for record in result]



