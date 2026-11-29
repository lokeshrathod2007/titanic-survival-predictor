import streamlit as st
import joblib
import numpy as np

model = joblib.load('titanic_model.pkl')

st.title('Titanic Survival Predictor')
st.write('Enter passenger details to predict survival')

pclass = st.selectbox('Passenger Class', [1, 2, 3])
sex = st.selectbox('Sex', ['Male', 'Female'])
age = st.slider('Age', 1, 80, 25)
sibsp = st.number_input('Number of Siblings/Spouses on board', 0, 8, 0)
parch = st.number_input('Number of Parents/Children on board', 0, 6, 0)
fare = st.number_input('Fare Paid', 0.0, 500.0, 32.0)
embarked = st.selectbox('Port of Embarkation', ['C', 'Q', 'S'])

if 'result' not in st.session_state:
    st.session_state.result = None

if st.button('Predict'):
    if age <= 0:
        st.session_state.result = ('warning', 'Please enter a valid age.')
    elif fare < 0:
        st.session_state.result = ('warning', 'Fare cannot be negative.')
    elif sibsp + parch > 10:
        st.session_state.result = ('warning', 'Family size seems too large. Please check your input.')
    else:
        sex_val = 1 if sex == 'Male' else 0
        embarked_val = {'C': 0, 'Q': 1, 'S': 2}[embarked]
        family_size = sibsp + parch + 1
        is_alone = 1 if family_size == 1 else 0

        import pandas as pd
        input_data = pd.DataFrame([[pclass, sex_val, age, sibsp, parch, fare, embarked_val, family_size, is_alone]], columns=['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize', 'IsAlone'])
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0][1]

        if prediction[0] == 1:
            st.session_state.result = ('success', f'Passenger SURVIVED with {probability*100:.2f}% probability')
        else:
            st.session_state.result = ('error', f'Passenger DID NOT SURVIVE with {(1-probability)*100:.2f}% probability')

if st.session_state.result:
    kind, msg = st.session_state.result
    if kind == 'success':
        st.success(msg)
    elif kind == 'error':
        st.error(msg)
    else:
        st.warning(msg)
        
