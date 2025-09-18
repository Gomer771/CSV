from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import pandas as pd
df = pd.read_csv("eat.csv")
text_primer = df['eat_type'].tolist()
label = df['usefuless'].tolist()

text_train, text_test, y_train, y_test = train_test_split(text_primer, label, test_size=0.2, random_state=42)
