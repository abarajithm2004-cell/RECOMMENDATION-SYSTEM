# collaborative_filtering.py
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Sample user–movie ratings
data = {
    'User': ['A', 'A', 'A', 'B', 'B', 'C', 'C', 'D', 'E', 'E'],
    'Movie': ['Inception', 'Titanic', 'Avatar', 'Inception', 'Avatar', 'Titanic', 'Avatar', 'Titanic', 'Inception', 'Avatar'],
    'Rating': [5, 4, 5, 4, 5, 4, 4, 2, 5, 3]
}
df = pd.DataFrame(data)

# Pivot to create User–Item matrix
user_item_matrix = df.pivot_table(index='User', columns='Movie', values='Rating').fillna(0)

# Compute similarity between users
user_similarity = cosine_similarity(user_item_matrix)
user_similarity_df = pd.DataFrame(user_similarity, index=user_item_matrix.index, columns=user_item_matrix.index)

def recommend_movies(target_user, top_n=2):
    # Get similar users
    similar_users = user_similarity_df[target_user].sort_values(ascending=False)
    similar_users = similar_users.drop(target_user)  # remove self
    
    # Weighted average of ratings from similar users
    weighted_ratings = user_item_matrix.T.dot(similar_users) / similar_users.sum()
    
    # Recommend movies not yet watched
    watched_movies = user_item_matrix.loc[target_user]
    recommendations = weighted_ratings[watched_movies[watched_movies == 0].index].sort_values(ascending=False)
    
    return recommendations.head(top_n)

print("Recommendations for User A:")
print(recommend_movies('A'))
# content_based_filtering.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample movie dataset
movies = pd.DataFrame({
    'title': ['Inception', 'Titanic', 'Avatar', 'The Dark Knight', 'Interstellar'],
    'genre': ['Action Sci-Fi', 'Romance Drama', 'Action Sci-Fi', 'Action Crime', 'Adventure Sci-Fi']
})

# Convert genre text to numeric vectors using TF-IDF
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['genre'])

# Compute similarity between movies
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Function to get recommendations
def get_recommendations(title, top_n=3):
    idx = movies[movies['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies['title'].iloc[movie_indices]

print("Movies similar to 'Inception':")
print(get_recommendations('Inception'))
