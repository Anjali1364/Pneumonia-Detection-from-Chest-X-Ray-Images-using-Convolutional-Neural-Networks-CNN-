#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

from keras.preprocessing import image

class_names=['Normal','Pneumonia']

model=tf.keras.models.load_model('pneumonia prediction model.h5')

st.title('Pneumonia Detection from Chest X-Ray')
st.write('Upload a chest X-Ray image to predict whether it shows signs of Pneumonia.')

uploaded_file=st.file_uploader('Choose and X-Ray image...')
if uploaded_file is not None:
    img=Image.open(uploaded_file).convert('RGB')
    st.image(img,caption='Successfully Uploaded Image',use_column_width=True)

    img=img.resize((32,32)) #resizing
    img_array=image.img_to_array(img)/255.0 #rescaling
    img_array=np.expand_dims(img_array,axis=0) # (32,32,3) --> (1,32,32,3)

    prediction=model.predict(img_array)
    confidence=float(prediction[0][0])

    if confidence>0.5:
        st.error(f'Prediction: Pneumonia | Model Confidence: {round(confidence*100,2)}')
    else:
        st.success(f'Prediction: Normal | Model Confidence: {round(confidence*100,2)}')




