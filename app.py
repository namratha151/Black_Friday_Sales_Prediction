
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Load trained model bundle
# --------------------------------

bundle = joblib.load("model_prod.pkl")

model = bundle["model"]
OHE = bundle["OHE"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]

# --------------------------------
# 2. Streamlit page configuration
# --------------------------------

st.set_page_config(
    page_title="Black Friday Prediction",
    page_icon="🛍️",
    layout="centered"
)

st.title("🛍️ Black Friday Sales Prediction")
st.write("Predict customer purchase amount using a trained KNN model.")

st.divider()

# --------------------------------
# 3. Customer details
# --------------------------------

st.subheader("Customer Details")

# Categorical inputs

age_group = st.selectbox(
    "Age Group",
    ["18-25", "26-35", "36-45", "46-55", "56+"]
)

gender = st.selectbox(
    "Gender",
    ["Female", "Male", "Other"]
)

city = st.selectbox(
    "City",
    [
        "Atlanta", "Chicago", "Dallas", "Houston",
        "Los Angeles", "Miami", "New York",
        "Phoenix", "San Francisco", "Seattle"
    ]
)

customer_segment = st.selectbox(
    "Customer Segment",
    ["Loyal", "New", "Returning", "VIP"]
)

product_category = st.selectbox(
    "Product Category",
    [
        "Accessories", "Beauty", "Books", "Clothing",
        "Electronics", "Footwear", "Groceries",
        "Home & Kitchen", "Sports", "Toys"
    ]
)

payment_method = st.selectbox(
    "Payment Method",
    [
        "Cash", "Credit Card", "Debit Card",
        "Gift Card", "Mobile Wallet", "PayPal"
    ]
)

# --------------------------------
# 4. Numerical inputs
# --------------------------------

st.subheader("Purchase Information")

original_price = st.number_input(
    "Original Price",
    min_value=0.0,
    value=1000.0,
    step=100.0
)

discount_pct = st.number_input(
    "Discount Percentage",
    min_value=0.0,
    max_value=100.0,
    value=10.0,
    step=1.0
)

quantity = st.number_input(
    "Quantity",
    min_value=1,
    value=1,
    step=1
)

purchase_hour = st.number_input(
    "Purchase Hour",
    min_value=0,
    max_value=23,
    value=12,
    step=1
)

# --------------------------------
# 5. Binary inputs
# --------------------------------

st.subheader("Purchase Timing")

is_weekend = st.selectbox(
    "Is Weekend?",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

is_black_friday = st.selectbox(
    "Is Black Friday?",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

st.divider()

# --------------------------------
# 6. Prediction
# --------------------------------

if st.button("Predict Purchase Amount", type="primary"):

    try:
        # Create input DataFrame
        input_df = pd.DataFrame({
            "original_price": [original_price],
            "discount_pct": [discount_pct],
            "quantity": [quantity],
            "purchase_hour": [purchase_hour],
            "age_group": [age_group],
            "gender": [gender],
            "city": [city],
            "customer_segment": [customer_segment],
            "product_category": [product_category],
            "payment_method": [payment_method],
            "is_weekend": [is_weekend],
            "is_black_friday": [is_black_friday]
        })

        # Separate features
        num_df = input_df[
            [
                "original_price",
                "discount_pct",
                "quantity",
                "purchase_hour"
            ]
        ]

        cat_df = input_df[
            [
                "age_group",
                "gender",
                "city",
                "customer_segment",
                "product_category",
                "payment_method"
            ]
        ]

        no_trans = input_df[
            ["is_weekend", "is_black_friday"]
        ]

        # Scale numerical features
        num_df_trans = pd.DataFrame(
            scaler.transform(num_df),
            columns=[
                "original_price",
                "discount_pct",
                "quantity",
                "purchase_hour"
            ]
        )

        # Encode categorical features
        cat_df_trans = pd.DataFrame(
            OHE.transform(cat_df),
            columns=OHE.get_feature_names_out()
        )

        # Combine all transformed features
        final_df = pd.concat(
            [
                cat_df_trans,
                num_df_trans,
                no_trans.reset_index(drop=True)
            ],
            axis=1
        )

        # Match training feature order
        final_df = final_df[feature_columns]

        # Make prediction
        prediction = model.predict(final_df)

        # Display result
        st.success("Prediction Successful!")

        st.metric(
            label="Predicted Purchase Amount",
            value=f"{prediction[0]:,.2f}"
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")
