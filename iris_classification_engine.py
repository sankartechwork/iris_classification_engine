'''--------------------------------------------------------------
#       Program     :   Task from 24.03.2026 
#       Author      :   Sankar
#       Date        :   24.03.2026
#       Task        :   Iris Classification Engine using Streamlit
--------------------------------------------------------------'''
#       Task Begin-----------------------------------------------
#       Task        :   Iris Classification Engine using Streamlit
import numpy as np, pandas as pd, streamlit as st, sklearn.datasets as skds
import sklearn.model_selection as skms, sklearn.ensemble as sken, altair as alt
import pickle as pkl
iris = skds.load_iris(as_frame=True)
x=iris.data
y=iris.target
splits=skms.train_test_split(x,y,test_size=0.2,train_size=0.8,random_state=42,stratify=y)
print(f"""
      \nFeature Names: {iris.feature_names}
      \nFeature Count: {iris.data.shape[1]}  
      \nTarget Names: {iris.target_names}
      \nSamples: {iris.data.shape[0]}
      \nTraining Samples: {splits[0].shape[0]}
      \nTraining Samples %: {splits[0].shape[0]/iris.frame.shape[0]*100:.2f}
      \nTesting Samples: {splits[1].shape[0]}
      \nTest Samples %: {splits[1].shape[0]/iris.frame.shape[0]*100:.2f}  
      \nTotal used Samples: {splits[0].shape[0]+splits[1].shape[0]}
      \nTotal used Samples %: {((splits[0].shape[0]+splits[1].shape[0])/iris.frame.shape[0])*100:.2f}
      \nTotal unused Samples: {iris.data.shape[0]-(splits[0].shape[0]+splits[1].shape[0])}""")

x_train, x_test, y_train, y_test = splits
model = sken.RandomForestClassifier()
model.fit(x_train,y_train)

with open("modelfile.pkl","wb") as model_file:
    pkl.dump(model,model_file)


st.title("Iris Classification Engine")
st.sidebar.title("Menu")
choice=st.sidebar.selectbox("Menu",["Home","Query"])
if choice=="Home":
    st.write("Feature Names:",iris.feature_names)
    st.write("Feature Names:",iris.data.shape[1])
    st.write("Target Names:", iris.target_names)
    st.write("Total Samples:", iris.data.shape[0])
if choice=="Query":
    for feature in iris.feature_names:
        st.slider(feature,float(x[feature].min()),float(x[feature].max()),float(x[feature].mean()))
    if st.button("Predict"):
        st.write("You are Ready to Predict!!!")
    
#       Task End-------------------------------------------------
