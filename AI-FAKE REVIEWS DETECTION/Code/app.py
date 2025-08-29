from flask import Flask, request, render_template, redirect, url_for, flash, session, get_flashed_messages
from flask_sqlalchemy import SQLAlchemy
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import os
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__, instance_relative_config=True)
app.secret_key = 'your_secret_key'  

if not os.path.exists('instance'):
    os.makedirs('instance')

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///C:/Users/LENOVO/Desktop/AI-FAKE REVIEWS DETECTION/Code/instance/reviews.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
#warning
db = SQLAlchemy(app)
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

    def __repr__(self):
        return f'<User {self.email}>'

reviews_df = pd.DataFrame(columns=['reviewerID', 'reviewContent'])
#empty data frame

def load_data(file_path):
    try:
        df = pd.read_csv(file_path)
        print("Data Load Complete")
        return df
    except FileNotFoundError:
        print("File not found. Please check the file path.")
        return pd.DataFrame()

def clean_data(df):
    df = df.dropna(subset=['reviewContent'])
    df['reviewContent'] = df['reviewContent'].fillna('')
    print("Data Cleaning Complete")
    return df

def feature_engineering(df):
    reviews = df['reviewContent'].tolist()
    vectorizer = TfidfVectorizer(min_df=1)
    tfidf_matrix = vectorizer.fit_transform(reviews)
    tfidf_sparse_matrix = csr_matrix(tfidf_matrix)

    cosine_similarities = cosine_similarity(tfidf_sparse_matrix, dense_output=False)
    cosine_similarities.setdiag(0)  

    max_similarities = cosine_similarities.max(axis=1).toarray().ravel()
    similarity_threshold = 0.9
    fake_reviews = df[max_similarities > similarity_threshold]
    fake_reviews['Maximum Content Similarity'] = max_similarities[max_similarities > similarity_threshold]
    
    print("Feature Engineering Complete")
    return fake_reviews[['reviewerID', 'Maximum Content Similarity', 'reviewContent']]

def detect_fake_review(new_review, reviews_df):
    combined_reviews = reviews_df['reviewContent'].tolist() + [new_review]
    
    vectorizer = TfidfVectorizer(min_df=1)
    tfidf_matrix = vectorizer.fit_transform(combined_reviews)
    cosine_similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

    max_similarity = max(cosine_similarities)  
    similarity_threshold = 0.9
    return max_similarity > similarity_threshold, max_similarity

@app.route('/')
def index():
    return redirect(url_for('login_page'))

@app.route('/signup', methods=['POST'])
def signup():
    full_name = request.form.get('full_name')
    email = request.form.get('email')
    password = request.form.get('password')
    existing_user = User.query.filter_by(email=email).first()
    if existing_user:
        flash('Email already exists', 'danger')  # Flash message for error
        return redirect(url_for('login_page'))
    
    # Create a new user and add it to the database
    hashed_password = generate_password_hash(password)  # Hash the password for security
    new_user = User(full_name=full_name, email=email, password=hashed_password)
    db.session.add(new_user)
    db.session.commit()

    flash('Signup successful! Please log in.', 'success')  # Flash message for success
    return redirect(url_for('login_page'))  # Redirect to the login page after signup

@app.route('/login', methods=['POST', 'GET'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):  # Check password using hashing
            session['user_id'] = user.id 
            flash("Logged in Successfully!", "success")  # Success message
            return redirect(url_for('home'))  # Redirect to home after login
        else:
            flash('Incorrect credentials', 'danger')  # Flash message for error
            return redirect(url_for('login_page'))  # Redirect to login page on error
    
    return render_template('login.html')  # Render login page

@app.route('/login_page', methods=['GET'])
def login_page():
    return render_template('login.html', messages=get_flashed_messages(with_categories=True))  # Display the login page

@app.route('/logout')
def logout():
    session.pop('user_id', None)  # Remove user from session
    flash("Logged out successfully.", "success")
    return redirect(url_for('login_page'))  # Redirect to login page

# The home route now checks if the user is logged in before rendering index.html
@app.route('/home', methods=['GET', 'POST'])
def home():
    global reviews_df
    
    if 'user_id' not in session:
        flash("Please log in to access the home page.", "danger")
        return redirect(url_for('login_page'))  # Redirect to login if not authenticated

    message = ""
    message_type = "success"  # Default message type
    
    if request.method == 'POST':
        # Handle CSV file upload
        if 'file' in request.files:
            file = request.files['file']
            if file:
                # Save the file to the correct folder dynamically
                upload_folder = 'Data'
                if not os.path.exists(upload_folder):
                    os.makedirs(upload_folder)
                
                file_path = os.path.join(upload_folder, file.filename)
                file.save(file_path)
                
                # Load, clean, and process data
                df = load_data(file_path)
                df = clean_data(df)
                reviews_df = df  # Store the uploaded data globally
                fake_reviews = feature_engineering(df)
                
                return render_template('index.html', fake_reviews=fake_reviews.to_dict(orient='records'))
        
        # Handle new manual review submission
        elif 'new_review' in request.form:
            new_review = request.form.get('new_review')
            if new_review:
                # Detect if the new review is fake based on cosine similarity
                is_fake, similarity_score = detect_fake_review(new_review, reviews_df)
                
                if is_fake:
                    message = f"Detected Review is fake. Cosine Similarity: {similarity_score:.2f}"
                    message_type = "danger"  # Set message type to red
                else:
                    message = "Detected Review is Genuine!"
                    message_type = "success"  # Set message type to green

                # Add the new review to the dataset
                new_entry = pd.DataFrame({'reviewerID': [len(reviews_df) + 1], 'reviewContent': [new_review]})
                reviews_df = pd.concat([reviews_df, new_entry], ignore_index=True)

                fake_reviews = feature_engineering(reviews_df)
                
                return render_template('index.html', fake_reviews=fake_reviews.to_dict(orient='records'), message=message, message_type=message_type)

    return render_template('index.html', fake_reviews=[], message="", message_type="")

if __name__ == '__main__':
    with app.app_context():
        db.create_all()  # Create the database tables within the application context
    app.run(debug=True)