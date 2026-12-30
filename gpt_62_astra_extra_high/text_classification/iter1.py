import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import execute
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

def fit(train,name):
    x,y=zip(*train)
    vector=CountVectorizer()
    model=MultinomialNB().fit(vector.fit_transform(x),y)
    return lambda docs: model.predict(vector.transform(docs))

METHOD="Unigram multinomial naive Bayes"

if __name__=="__main__": execute(__file__,METHOD,fit)

