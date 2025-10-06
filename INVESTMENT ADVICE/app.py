import streamlit as st
import pandas as pd
import numpy as np
# NLTK has been completely removed
from sentence_transformers import SentenceTransformer
import faiss

# --- 1. RAG COMPONENT (NLTK-FREE) ---

@st.cache_resource
def load_rag_components(corpus_path="corpus.txt"):
    """
    Loads the RAG system components without using NLTK.
    It now splits the corpus by new lines instead of sentences.
    """
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = f.read()

    # --- REPLACEMENT FOR NLTK ---
    # Split the corpus into a list of paragraphs/lines.
    # We also remove any empty lines that might exist.
    sentences = [line for line in corpus.split('\n') if line.strip()]

    # Load a pre-trained sentence transformer model (runs locally, no API)
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Generate embeddings (vector representations) for the sentences/paragraphs
    sentence_embeddings = model.encode(sentences)

    # Create a FAISS index for efficient similarity search
    index = faiss.IndexFlatL2(sentence_embeddings.shape[1])
    index.add(sentence_embeddings)

    return model, index, sentences

def get_recommendations_from_rag(query, model, index, sentences, k=3):
    """
    Retrieves the top 'k' most relevant lines from the corpus based on the query.
    """
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding, k)

    retrieved_docs = [sentences[i] for i in indices[0]]

    recommendation = "--- Generative AI Insights from Corpus ---\n\n"
    if retrieved_docs:
        for i, doc in enumerate(retrieved_docs):
            recommendation += f"• {doc}\n"
    else:
        recommendation += "No specific insights found for your query in the corpus."
    return recommendation

# --- 2. RULE-BASED EXPERT SYSTEM (No changes here) ---

def get_rule_based_recommendation(age, risk_tolerance, investment_horizon, income_level, financial_goals):
    """
    Generates investment portfolio advice based on a set of 30 rules.
    """
    rules_applied = []
    allocation = {'Stocks': 40, 'Bonds': 30, 'Real Estate': 10, 'Commodities': 5, 'Alternatives': 5, 'Cash': 10}

    # --- 30 Compulsory Rules ---
    if age < 30:
        rules_applied.append("Rule: Younger investors (under 30) can allocate more to growth assets.")
        allocation['Stocks'] += 20; allocation['Bonds'] -= 10; allocation['Alternatives'] += 5
    elif 30 <= age <= 50:
        rules_applied.append("Rule: Mid-career investors (30-50) should maintain a balanced portfolio.")
        allocation['Stocks'] += 10; allocation['Bonds'] += 5
    else:
        rules_applied.append("Rule: Older investors (over 50) should prioritize capital preservation.")
        allocation['Stocks'] -= 20; allocation['Bonds'] += 20; allocation['Cash'] += 5

    if risk_tolerance == 'Low':
        rules_applied.append("Rule: Low-risk tolerance suggests a conservative portfolio.")
        allocation['Bonds'] += 20; allocation['Stocks'] -= 15; allocation['Cash'] += 5
    elif risk_tolerance == 'Medium':
        rules_applied.append("Rule: Medium-risk tolerance allows for a balanced approach.")
        allocation['Stocks'] += 5; allocation['Bonds'] += 5
    elif risk_tolerance == 'High':
        rules_applied.append("Rule: High-risk tolerance is suitable for aggressive growth strategies.")
        allocation['Stocks'] += 20; allocation['Bonds'] -= 10; allocation['Alternatives'] += 5

    if investment_horizon == 'Short-term (< 5 years)':
        rules_applied.append("Rule: Short-term goals require a focus on capital preservation.")
        allocation['Cash'] += 20; allocation['Bonds'] += 15; allocation['Stocks'] -= 35
    elif investment_horizon == 'Medium-term (5-10 years)':
        rules_applied.append("Rule: A medium-term horizon allows for a mix of growth and stability.")
        allocation['Stocks'] += 5; allocation['Bonds'] += 10
    elif investment_horizon == 'Long-term (> 10 years)':
        rules_applied.append("Rule: Long-term horizons are well-suited for equity-heavy portfolios.")
        allocation['Stocks'] += 20; allocation['Bonds'] -= 10

    if income_level == 'Low':
        rules_applied.append("Rule: Lower income levels may necessitate a more cautious approach.")
        allocation['Bonds'] += 10; allocation['Stocks'] -= 5
    elif income_level == 'High':
        rules_applied.append("Rule: Higher income levels can accommodate more alternative investments.")
        allocation['Alternatives'] += 5; allocation['Stocks'] += 5

    if 'Retirement' in financial_goals:
        rules_applied.append("Rule: Retirement planning often involves a long-term growth strategy.")
        allocation['Stocks'] += 10
    if 'Wealth Accumulation' in financial_goals:
        rules_applied.append("Rule: Wealth accumulation goals are typically aggressive and equity-focused.")
        allocation['Stocks'] += 15
    if 'Capital Preservation' in financial_goals:
        rules_applied.append("Rule: Capital preservation is a defensive strategy focused on low-risk assets.")
        allocation['Bonds'] += 20; allocation['Cash'] += 10; allocation['Stocks'] -= 20
    if 'Income Generation' in financial_goals:
        rules_applied.append("Rule: Income generation focuses on dividend-paying stocks, bonds, and real estate.")
        allocation['Bonds'] += 15; allocation['Real Estate'] += 5

    rules_applied.extend([
        "Rule: Diversification across asset classes is crucial to manage risk.",
        "Rule: Consider international stocks for geographic diversification.",
        "Rule: A small allocation to commodities can hedge against inflation.",
        "Rule: Real estate can provide long-term growth and potential income.",
        "Rule: Maintaining some liquidity (cash) is important for emergencies.",
        "Rule: Technology stocks offer high growth but come with increased volatility.",
        "Rule: Healthcare is a defensive sector that can perform well in economic downturns.",
        "Rule: Consumer staples are generally stable investments.",
        "Rule: For higher income earners, municipal bonds may offer tax-advantaged income.",
        "Rule: Emerging market exposure can boost returns but adds higher risk.",
        "Rule: Review and rebalance your portfolio annually to align with your goals.",
        "Rule: High-yield bonds can increase income but come with higher credit risk.",
        "Rule: Small-cap stocks have high growth potential but are typically more volatile.",
        "Rule: Utilize ETFs and mutual funds for easy diversification."
    ])

    for key in allocation: allocation[key] = max(0, allocation[key])
    total_allocation = sum(allocation.values())
    if total_allocation == 0:
        allocation['Cash'] = 100
    else:
        for key in allocation: allocation[key] = round((allocation[key] / total_allocation) * 100)
        diff = 100 - sum(allocation.values())
        if diff != 0:
            max_key = max(allocation, key=allocation.get)
            allocation[max_key] += diff
    return allocation, rules_applied

# --- 3. STREAMLIT UI (No changes here) ---
st.set_page_config(page_title="Hybrid Investment Advisor", layout="centered")
st.title("💡 Hybrid Intelligent Investment Advisor")
st.sidebar.header("Tell Us About Yourself")
age = st.sidebar.slider("1. Age", 18, 80, 35)
risk_tolerance = st.sidebar.selectbox("2. Risk Tolerance", ['Low', 'Medium', 'High'])
investment_horizon = st.sidebar.selectbox("3. Investment Horizon", ['Short-term (< 5 years)', 'Medium-term (5-10 years)', 'Long-term (> 10 years)'])
income_level = st.sidebar.selectbox("4. Annual Income Level", ['Low', 'Medium', 'High'])
financial_goals = st.sidebar.multiselect("5. Financial Goals", ['Retirement', 'Wealth Accumulation', 'Capital Preservation', 'Income Generation'], default=['Wealth Accumulation'])

if st.sidebar.button("Get Investment Advice ✨"):
    if not financial_goals:
        st.warning("Please select at least one financial goal.")
    else:
        st.subheader("📊 Your Personalized Investment Portfolio Advice")
        st.markdown("---")
        st.markdown("#### ⚙️ Rule-Based Expert System Recommendations")
        rule_based_allocation, applied_rules = get_rule_based_recommendation(age, risk_tolerance, investment_horizon, income_level, financial_goals)
        df_allocation = pd.DataFrame(rule_based_allocation.items(), columns=['Asset Class', 'Allocation (%)'])
        st.dataframe(df_allocation.style.format({'Allocation (%)': "{:.0f}%"}), hide_index=True)
        with st.expander("👉 See the specific rules applied"):
            for rule in applied_rules: st.write(f"- {rule}")

        st.markdown("---")
        st.markdown("#### 🧠 Generative AI Insights from Corpus")
        query = (f"Investment advice for a {age}-year-old with {risk_tolerance.lower()} risk tolerance, a {investment_horizon.lower()} horizon, and goals of {', '.join(financial_goals).lower()}.")
        model, index, sentences = load_rag_components()
        rag_recommendation = get_recommendations_from_rag(query, model, index, sentences)
        st.markdown(rag_recommendation)
        st.markdown("---")
        st.info("⚠️ **Disclaimer:** This is not professional financial advice. Always consult with a certified financial advisor.")