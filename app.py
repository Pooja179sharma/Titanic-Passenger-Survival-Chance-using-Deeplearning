import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

st.title('Passenger survival chance  Predictor in Titanic using DL ')
pclass=st.slider("Enter Passenger class for the User ",1,3)
sex=st.selectbox("Enter Passenger Sex",['male','female'])
age=st.number_input("Enter Age of the passenger")
sibsp=st.slider("Enter the number of total number of sibling and spouse",1,8)
parch=st.slider("Enter passenger  total number of Parent and Child",1,6)
fare=st.number_input("Enter Fare of the passenger")
embarked=st.selectbox("Enter the passenger started Journey point",['Chebourg','Queenstown','Southampton'])

data=pd.DataFrame([{'Pclass':pclass,'Sex':sex,'Age':age,'SibSp':sibsp,'Parch':parch,'Fare':fare,'Embarked':embarked}])
# if st.button('Data'):
#  st.write(data)
with open('label_encoder.pkl','rb') as file:
    label=pickle.load(file)

with open('one_hot_encoder.pkl','rb') as file:
    one_hot=pickle.load(file)

with open('scaler.pkl','rb') as file:
    scale=pickle.load(file)
model=load_model('model.h5')

data['Sex']=label.transform(data['Sex'])

embarked=one_hot.transform(data[['Embarked']])

embarked=pd.DataFrame(embarked,columns=one_hot.get_feature_names_out())
data=pd.concat([data.drop(columns=['Embarked']),embarked],axis=1)

data[['Pclass','SibSp','Parch','Fare']]=scale.transform(data[['Pclass','SibSp','Parch','Fare']])
y=model.predict(data)
y=y[0][0]

def chance(y):
    if y>.50:
        return 'Passenger Survive'
    else:
        return 'Passenger Not Survive'
if st.button('Predict Survive Chance'):
    st.write('Probability of Passenger Survive Chance',y)
    st.write(chance(y))