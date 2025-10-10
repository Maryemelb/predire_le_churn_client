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

def encode_data(prepared_data):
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
    # encoded_data = encode_data(data)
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
    return y_pred, y_test, X_test

# Normalize
def normalize_data(data):
    new_data= data[['TotalCharges','MonthlyCharges','tenure']]
    print(new_data)
    scaler= StandardScaler()
    normalized_data= scaler.fit_transform(new_data)
    # normalized_data_array= pd.array([normalized_data])
    normalized= pd.DataFrame(
         data=normalized_data,
         columns= ['TotalCharges','MonthlyCharges','tenure']
    )
    encoded = encode_data(data).drop(columns= ['TotalCharges','MonthlyCharges','tenure'])

    final_data= pd.concat([normalized, encoded],axis=1)
    return final_data


data= pd.read_csv('data.csv')
prepared_data= prepare_data(data)
encoded_data = encode_data(prepared_data)
splited_data1 = split_data(encoded_data)
print(train_model(splited_data1,LogisticRegression))
print(train_model(splited_data1,SVC))
print(normalize_data(prepared_data))
splited_data = split_data(normalize_data(prepared_data))
print(splited_data)
print(train_model(splited_data, LogisticRegression))
