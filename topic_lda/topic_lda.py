import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Load text data (subset of 20 Newsgroups)
categories = ['sci.space', 'rec.sport.hockey', 'talk.politics.guns']
data = fetch_20newsgroups(subset='train', categories=categories,
                          remove=('headers', 'footers', 'quotes'))

# Vectorize text
vectorizer = CountVectorizer(max_df=0.95, min_df=2,
                              max_features=1000, stop_words='english')
X = vectorizer.fit_transform(data.data)

# Fit LDA
n_topics = 3
lda_model = LatentDirichletAllocation(n_components=n_topics,
                                       max_iter=10,
                                       random_state=42)
lda_model.fit(X)

# Print top words per topic
feature_names = vectorizer.get_feature_names_out()
def print_top_words(model, feature_names, n_top=10):
    for idx, topic in enumerate(model.components_):
        top_words = [feature_names[i] for i in topic.argsort()[:-n_top - 1:-1]]
        print(f"Topic #{idx}: {' | '.join(top_words)}")

print_top_words(lda_model, feature_names)

# Visualize topic distribution for first 5 docs
doc_topics = lda_model.transform(X[:5])
x = np.arange(n_topics)
for i, dist in enumerate(doc_topics):
    plt.bar(x + i * 0.15, dist, width=0.15, label=f"Doc {i+1}")
plt.xticks(x + 0.3, [f"Topic {i}" for i in range(n_topics)])
plt.title("Topic Distribution per Document")
plt.legend()
plt.savefig("topic_distribution.png")
plt.show()