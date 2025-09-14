import streamlit as st

st.set_page_config(
    page_title="Welcome to the XGBoost Trainer",
    page_icon="👋",
    layout="wide"
)

st.title("Welcome to the Interactive XGBoost Regression Trainer 👋")

st.markdown("""
This application is a three-step tool designed to help you train an XGBoost regression model and use it for predictions without writing any code.

### How to Use This App:

1.  **Navigate to `1_Data_Upload`**:
    * Use the sidebar on the left to go to the first page.
    * Upload your dataset (CSV, Excel, JSON, or TXT) or use the sample dataset.
    * Preview your data and remove any unnecessary columns.

2.  **Navigate to `2_XGBoost_Regression`**:
    * Once your data is preprocessed, head to the second page.
    * Select your target variable (the column you want to predict).
    * Adjust the XGBoost hyperparameters to fine-tune your model.
    * Click the "Train Model" button to see the results, including performance metrics and feature importance.
    * Download the trained model for offline use.

3.  **Navigate to `3_Inference`**:
    * After training a model, go to the third page.
    * You can either enter values manually for a single prediction or upload a CSV file for bulk predictions.

**Ready to start? Select `1_Data_Upload` from the sidebar!**
""")

st.info("This is a multi-page Streamlit application. The pages are listed in the sidebar.")

st.image("https://i.imgur.com/gYv6T3s.png", caption="Navigate using the sidebar to begin.", use_column_width=True)