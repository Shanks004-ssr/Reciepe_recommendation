from flask import Flask, request, render_template
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load and prepare data
df = pd.read_csv("combined_output.csv")
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['ingredients_str'])

def recommend_recipes(user_ingredients, top_n=5):
    user_input = ' '.join(user_ingredients).lower()
    user_vec = vectorizer.transform([user_input])
    similarity_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    top_indices = similarity_scores.argsort()[-top_n:][::-1]
    return df.iloc[top_indices][['name', 'image', 'url', 'ingredients', 'method']]

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    if request.method == 'POST':
        ingredients_input = request.form['ingredients']
        ingredients_list = [i.strip().lower() for i in ingredients_input.split(',') if i.strip()]
        recommendations = recommend_recipes(ingredients_list).to_dict(orient='records')
    return render_template('index.html', recommendations=recommendations)

if __name__ == '__main__':
    app.run(debug=True)
