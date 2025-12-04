import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error
data = pd.read_csv('/content/train.csv')
test = pd.read_csv('/content/train.csv')
data = data.drop(['Name','Cabin','PassengerId','Ticket','Fare','Embarked','SibSp','Parch'],axis='columns')
test = test.drop(['Name','Cabin','PassengerId','Ticket','Fare','Embarked','SibSp','Parch'],axis='columns')
data.head()

label_encoder = LabelEncoder()
data['Sex'] = label_encoder.fit_transform(data['Sex'])
test['Sex'] = label_encoder.fit_transform(test['Sex'])

data.isna().any()
data = data.dropna(subset=['Age'])
test = test.dropna(subset=['Age'])
data.isna().any()

data = data[data.duplicated()]
features = data.drop(['Survived'],axis='columns')
features
target = data['Survived']
features


