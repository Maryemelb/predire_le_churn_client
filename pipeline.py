#before correlation I need to normalize data
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

import pandas as pd
import numpy as np
def prepare_data(data):
   data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
   data['TotalCharges']=data['TotalCharges'].fillna(data['TotalCharges'].mean())
   new_data = data.drop(columns=['gender','customerID','Partner'])
   return new_data

def encode_data(data):
   prepared_data=  prepare_data(data)
   Le = LabelEncoder()
   columns_list= ['Dependents', 'PhoneService', 'MultipleLines','Churn',
       'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
       'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
       'PaperlessBilling', 'PaymentMethod']
   for i in columns_list:
       prepared_data[i] = Le.fit_transform(data[i])
   return prepared_data       

# def split_data(data):
#     X= data.
def split_data(data):
    encoded_data = encode_data(data)
    X= encoded_data.drop(columns=['Churn'])
    y= encoded_data['Churn']
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=100)
    return X_train, X_test, y_train, y_test

def train_model(data, model):
 
    X_train, X_test, y_train, y_test= split_data(data)
    try:
            md= model(max_iter=5000, class_weight='balanced')

    except TypeError:
          md= model()
    md.fit(X_train, y_train)
    y_pred= md.predict(X_test)
    return y_pred, y_test

# Normalize
def normalize_data(data):
    new_data= pd.concat([data[['TotalCharges', 'SeniorCitizen', 'tenure', 'MonthlyCharges']], encode_data(data)], axis=1)
    scaler= StandardScaler()
    normalized_data= scaler.fit_transform(new_data)
    return normalized_data

data= pd.read_csv('data.csv')
prepare_data(data)
encode_data(data)
split_data(data)
print(train_model(data,LogisticRegression))
