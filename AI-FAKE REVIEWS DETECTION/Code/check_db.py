import sqlite3

# Connect to SQLite database
conn = sqlite3.connect('instance/reviews.db')

# Create a cursor object
cursor = conn.cursor()

# Create a users table
cursor.execute('''
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL
)
''')

# Commit the changes and close the connection
conn.commit()
conn.close()

print("Database and users table created successfully.")