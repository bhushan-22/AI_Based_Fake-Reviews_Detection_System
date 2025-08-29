import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import pairwise_distances

def load_data():
    
    try:
        df = pd.read_csv('Data/df.csv') 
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
    df2 = pd.DataFrame(columns=['reviewerID', 'Maximum Content Similarity'])
    
    for _, row in df.iterrows():
        reviewer_id = row['reviewerID']
        reviews = row['reviewContent']
        
        if pd.isna(reviews) or not reviews:
            print(f"Skipping empty or NaN review for reviewer {reviewer_id}")
            continue
        
        try:
            vector = TfidfVectorizer(min_df=1)  # Set min_df to 1
            tfidf = vector.fit_transform([reviews])
            
            # Compute cosine similarity
            cosine = 1 - pairwise_distances(tfidf, metric='cosine')
            max_sim = np.max(cosine)  # Get maximum similarity score
            
            # Append results to DataFrame
            temp_df = pd.DataFrame({'reviewerID': [reviewer_id], 'Maximum Content Similarity': [max_sim]})
            df2 = pd.concat([df2, temp_df], ignore_index=True)
        
        except Exception as e:
            print(f"Error processing reviewer {reviewer_id}: {e}")
    
    print("Feature Engineering Complete")
    return df2

def main():
    print("Loading Data from Database")
    df = load_data()
    
    if df.empty:
        print("No data to process.")
        return
    
    print("Cleaning Data")
    df = clean_data(df)
    
    print("Feature Engineering: Creating New Features")
    df2 = feature_engineering(df)
    
    # Print the resulting DataFrame
    print(df2.head())  # Print first few rows of the resulting DataFrame
    # Optionally save the results to a CSV file
    df2.to_csv('Data/feature_engineered_data.csv', index=False)

if __name__ == "__main__":
    main()
