import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import plotly.express as px
import plotly.graph_objects as go
import joblib



# Define the layout
st.set_page_config(
    page_title="Fake News Detection",
    page_icon=":newspaper:",
    layout="wide",
)

# Define the navigation menu
nav_menu = ["Home", "About the project", "Try the Demo"]

with st.sidebar:
    selected_page = option_menu(
        menu_title=None,
        options=nav_menu,
    )


# Define the pages
if selected_page == "Home":
    st.title("Fake News Detection App")
    st.subheader("Identify Misinformation with Machine Learning")
    st.markdown("""
    This app utilizes the power of machine learning to help you identify fake news articles. With the increasing prevalence of misinformation in today's digital world, it's crucial to have tools that can distinguish between reliable and misleading information. 

    Using a trained Light Gradient Boosting Machine model, this app analyzes various features of a news article to assess its credibility. It provides you with a prediction on the likelihood of the article being fake or genuine, helping you make more informed decisions about the information you consume.

    Whether you're a journalist, researcher, or simply a concerned citizen, this app aims to empower you with the ability to critically evaluate news articles and combat the spread of misinformation.

    ### How to Use

    1. Copy and paste the text (title and content) of the news article you want to evaluate into the input box.
    2. Click on the "Make Prediction" button to analyze the article.
    3. The app will provide you with a prediction on whether the article is fake or genuine, along with a confidence score.
    4. Take the prediction into consideration when evaluating the credibility of the article.

    ### Disclaimer

    While this app leverages machine learning algorithms to detect patterns in news articles, it's important to note that no model is perfect. Always exercise critical thinking and verify information from multiple reliable sources before drawing conclusions.

    We hope this app helps you in your quest for accurate and reliable information!

    **Note:** This app is for educational and demonstration purposes only. The model's performance may vary, and it should not be solely relied upon to determine the authenticity of news articles.
    """)


elif selected_page == "About the project":
    st.title("About the project")
    st.markdown("""
    The rise of social media platforms and the widespread use of the internet have revolutionized the way we consume news and information. 
    However, with this increased access to news and information comes the risk of misinformation and fake news spreading rapidly.
    Fake news can be defined as intentionally false or misleading information that is spread through traditional and social media platforms.

    Due to an increasing amount of digital platforms without journalistic background checks, 
    it becomes more and more difficult to differentiate fake news from real news. 
    The impact of fake news can be severe, leading to distorted public perception, social polarization, and even financial and political consequences.
    In the domain of climate change for instance, climate misinformation can lead to extremely different world-views and might increase the share of people who do not see our climate crisis as such 
    ([source](https://www.stockholmresilience.org/news--events/climate-misinformation/chapter-1--what-is-climate-mis--and-disinformation-and-why-should-we-care.html)).
    How can we find a global solution to tackle climate change if people from around the world do not even believe that the climatic change we observe nowadays is human-made and that we need to act now to mitigate severe future consequences?

    To address this problem of misinformation, many organizations and individuals have turned to data science and machine learning algorithms to detect fake news and improve the accuracy and reliability of news reporting. 

    We use a subset of the fifth installment of the nela-gt datasets, containing 2 datasets to model a fake news classifier:
    
    1. nela-gt-22.db (SQLite 3 database containing the collected articles)
    2. labels_all_2022.csv (document with additional information on the sources)

    The datasets have been created with scientific rigor and are freely available.

    In this project we aim to predict fake news and real news from the title and content of an article. Thus, we have a classification problem that we tackle with data science techniques.
    """)


elif selected_page == "Try the Demo":
    st.title("Try the Demo")

    def predict_fake_news(content, title, vectorizer_content, vectorizer_title, model):
        # Vectorize the content and title
        X_content = vectorizer_content.transform([content])
        X_title = vectorizer_title.transform([title])

        # Concatenate the content and title vectors
        X = pd.concat([pd.DataFrame(X_content.toarray()), pd.DataFrame(X_title.toarray())], axis=1)

        # Make predictions
        probability = model.predict(X)[0]

        return probability


    def main():
        st.title("Fake News Detector")
        st.subheader("Enter the text to analyze. In order for the detector to make a valid predictions, both input fields should contain information.")
        
        # Input text for title
        title = st.text_input("Enter the title", "")

        # Input text area for content
        content = st.text_area("Enter the content", "")

        # Make prediction button
        if st.button("Make Prediction"):
            # Load the pre-trained model and vectorizers
            model = joblib.load("model_LightGBM1000_tfidf.joblib")
            vectorizer_content = joblib.load("vectorizer1_tfidf.pkl")
            vectorizer_title = joblib.load("vectorizer2_tfidf.pkl")

            # Perform prediction only if both title and content are provided
            if title and content:
                # Perform prediction
                probability = predict_fake_news(content, title, vectorizer_content, vectorizer_title, model)

                # Display the prediction result
                if probability > 0.5:
                    prediction = "Warning! This text may contain Fake News"
                else:
                    prediction = "Looks like reliable text"
                st.write(f"<h2>{prediction}</h3>", unsafe_allow_html=True)

                # Display probability graph
                fig = px.bar(
                    x=["Real News", "Fake News"],
                    y=[1 - probability, probability],
                    labels={"x": "News Category", "y": "Probability"},
                    color=["Real News", "Fake News"],
                    color_discrete_sequence=["green", "red"],
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig)
            else:
                st.write("In order for the detector to make valid predictions, both input fields should contain information.")


    if __name__ == "__main__":
        main()

# Sidebar
st.sidebar.markdown("---")
st.sidebar.title("Datascientist Bootcamp 'DataScientest'")
st.sidebar.subheader('July 2023\n')

st.sidebar.title("App created by:")
st.sidebar.write("Amer Osmanovic ([LinkedIn](https://www.linkedin.com/in/amer-osmanovic))")
st.sidebar.write("Ronny Storch ([LinkedIn](https://www.linkedin.com/in/ronny-storch-80b386271))")
st.sidebar.write("Dr. Elisa Hofmann ([LinkedIn](https://de.linkedin.com/in/elisa-hofmann))")

st.sidebar.title("Mentor:")
st.sidebar.write("Sarah Le Net")

st.sidebar.title("GitHub Repository")
st.sidebar.write("[link](https://github.com/AlfaKoder/fakenews-classification)")
