import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

#Our dataset
df = pd.read_csv("Churn_Modelling.csv")

#Remove unnecessary columns
df = df.drop(["RowNumber","CustomerId","Surname"],axis=1)

#Category of numeric and categorical column
category_col = ["Gender","Geography","HasCrCard","IsActiveMember"]

num_col = ['CreditScore', 'Age', 'Tenure','Balance', 'NumOfProducts', 'EstimatedSalary',]

#Use of PIPELINE
#Encoding and scaling of values
preprocessor = ColumnTransformer(transformers=[("num",StandardScaler(),num_col),("category",OneHotEncoder(handle_unknown="ignore"),category_col)])

pipeline = Pipeline(steps=[("preprocessing",preprocessor),("model",LogisticRegression(max_iter=1000))])

#Defining feature and target column
X = df.drop("Exited",axis=1)
Y = df["Exited"]

#splitting data for training and testing
xtrain,xtest,ytrain,ytest = train_test_split(X,Y,random_state=42,test_size=0.2)

#Training and prediction of dataset values
pipeline.fit(xtrain,ytrain)
prediction = pipeline.predict(xtest)

#evaluation of model by confusion_matrix
print(confusion_matrix(ytest,prediction))

#Tunning of threshold
for t in [0.4,0.3,0.2]:
    chances = pipeline.predict_proba(xtest)[:,1]
    prob = (chances >= t).astype(int)
    print(confusion_matrix(ytest,prob))


#Second pipeline for Random forest model
pipeline2 = Pipeline(steps=[("preprocessing",preprocessor),("model",RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1))])

#Training and testing of dataset values
pipeline2.fit(xtrain,ytrain)
prediction2 = pipeline2.predict(xtest)

#Evaluating model by confusion_matrix
print(confusion_matrix(ytest,prediction2))
