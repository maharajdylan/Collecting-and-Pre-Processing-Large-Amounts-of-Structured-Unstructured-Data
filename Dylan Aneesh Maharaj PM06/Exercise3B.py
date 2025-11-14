import json
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords

# Download stopwords (only once)
nltk.download('stopwords')

# ✅ Load JSON file 
data = []
with open('News_Category_Dataset_v3.json', 'r', encoding='utf-8') as file:
    for line in file:
        data.append(json.loads(line))

# Convert to DataFrame
news_df = pd.DataFrame(data)

# Remove duplicates
news_df.drop_duplicates(inplace=True)

# Convert text to lowercase
news_df['headline'] = news_df['headline'].str.lower()

# Remove punctuation and stopwords
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'[^\w\s]', '', str(text))  # Remove punctuation
    words = text.split()
    return ' '.join([word for word in words if word not in stop_words])

news_df['clean_headline'] = news_df['headline'].apply(clean_text)

# Save cleaned dataset
news_df.to_json('news_clean.json', orient='records', lines=True, force_ascii=False)

print("✅ News dataset cleaned and saved successfully as 'news_clean.json'")
