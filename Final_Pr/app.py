        total = st.number_input('Total Charges', min_value=0.0, value=840.0)
    services = st.multiselect('Additional Services', ['Online Security', 'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV', 'Streaming Movies'])
    submitted = st.form_submit_button('Predict Churn')

if submitted:
    group = 0 if tenure <= 12 else 1 if tenure <= 36 else 2 if tenure <= 60 else 3
    customer = pd.DataFrame([{
        'gender': int(gender == 'Male'),
        'SeniorCitizen': int(senior == 'Yes'),
        'Partner': int(partner == 'Yes'),
        'Dependents': int(dependents == 'Yes'),
        'tenure': tenure,
        'PhoneService': int(phone == 'Yes'),
        'MultipleLines': multiple if phone == 'Yes' else 'No phone service',
        'InternetService': internet,
        'Contract': contract,
        'PaperlessBilling': int(paperless == 'Yes'),
        'PaymentMethod': payment,
        'MonthlyCharges': monthly,
        'TotalCharges': total,
        'tenure_group': group,
        'num_services': len(services) if internet != 'No' else 0,
        'AutoPay': int('automatic' in payment)
    }])
    customer = customer[list(model.feature_names_in_)]
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]
    st.subheader('Prediction Result')
    if prediction == 1:
        st.warning('Customer is likely to churn.')
    else:
        st.success('Customer is likely to stay.')
    st.metric('Estimated Churn Probability', f'{probability:.2%}')
