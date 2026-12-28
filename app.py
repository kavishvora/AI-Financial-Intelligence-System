
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Financial Intelligence",
    page_icon="💰",
    layout="wide"
)

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    data = pd.read_csv("transactions.csv")
    data["Date"] = pd.to_datetime(data["Date"])
    return data

try:
    data = load_data()
except Exception as e:
    st.error(f"Could not load transactions.csv: {e}")
    st.stop()

# ==========================================
# PROJECT HEADER
# ==========================================

st.title("💰 AI Financial Intelligence System")

st.markdown(
    "### Smart Expense Analysis | Anomaly Detection | Spending Prediction"
)

st.divider()

# ==========================================
# FINANCIAL CALCULATIONS
# ==========================================

total_expenses = data["Amount"].sum()
average_expense = data["Amount"].mean()
highest_expense = data["Amount"].max()
lowest_expense = data["Amount"].min()
total_transactions = len(data)

category_expenses = data.groupby("Category")["Amount"].sum()

# ==========================================
# TOP FINANCIAL METRICS
# ==========================================

st.subheader("📊 Financial Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Expenses", f"₹{total_expenses:,.0f}")
col2.metric("Average Expense", f"₹{average_expense:,.2f}")
col3.metric("Highest Expense", f"₹{highest_expense:,.0f}")
col4.metric("Transactions", total_transactions)

st.divider()

# ==========================================
# EXPENSE VISUALIZATION
# ==========================================

st.subheader("📈 Expense Analysis")

tab1, tab2, tab3 = st.tabs(
    ["Category Pie Chart", "Category Bar Chart", "Monthly Trend"]
)

with tab1:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.pie(
        category_expenses,
        labels=category_expenses.index,
        autopct="%1.1f%%",
        startangle=90
    )
    ax.set_title("Category-wise Expense Distribution")
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(category_expenses.index, category_expenses.values)
    ax.set_title("Expenses by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Amount (INR)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    monthly_data = data.copy()
    monthly_data["Month"] = monthly_data["Date"].dt.to_period("M")

    monthly_expenses = monthly_data.groupby("Month")["Amount"].sum()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        monthly_expenses.index.astype(str),
        monthly_expenses.values,
        marker="o"
    )
    ax.set_title("Monthly Spending Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Amount (INR)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.divider()

# ==========================================
# AI ANOMALY DETECTION
# ==========================================

st.subheader("🤖 Unusual Expense Detection")

anomaly_model = IsolationForest(
    contamination=0.1,
    random_state=42
)

data["Anomaly"] = anomaly_model.fit_predict(data[["Amount"]])

unusual_expenses = data[data["Anomaly"] == -1]

st.metric("Unusual Transactions Detected", len(unusual_expenses))

if len(unusual_expenses) > 0:
    st.warning("The model identified some unusual transactions.")
    st.dataframe(
        unusual_expenses[
            ["Date", "Category", "Description", "Amount"]
        ],
        use_container_width=True
    )
else:
    st.success("No unusual transactions detected.")

st.caption(
    "Note: An unusual transaction is an outlier, not necessarily fraud."
)

st.divider()

# ==========================================
# MONTHLY EXPENSE PREDICTION
# ==========================================

st.subheader("🔮 Monthly Expense Prediction")

monthly_expenses = data.groupby(
    data["Date"].dt.to_period("M")
)["Amount"].sum()

if len(monthly_expenses) >= 3:

    # Exclude January because its spending is unusually high
    training_expenses = monthly_expenses.iloc[1:]

    if len(training_expenses) >= 2:

        X = np.arange(
            1, len(training_expenses) + 1
        ).reshape(-1, 1)

        y = training_expenses.values

        regression_model = LinearRegression()
        regression_model.fit(X, y)

        next_month = np.array(
            [[len(training_expenses) + 1]]
        )

        predicted_expense = regression_model.predict(next_month)[0]

        st.metric(
            "Predicted Next Month's Expenses",
            f"₹{predicted_expense:,.2f}"
        )

        st.write("Monthly spending history:")
        st.dataframe(
            monthly_expenses.rename("Total Expenses (₹)"),
            use_container_width=True
        )

        st.caption(
            "Demonstration forecast using sample historical data. "
            "January is excluded because its spending is unusually high."
        )

    else:
        st.info("More monthly data is needed for prediction.")

else:
    st.info("Add at least three months of transactions for prediction.")

st.divider()

# ==========================================
# AI FINANCIAL INSIGHTS
# ==========================================

st.subheader("💡 AI Financial Insights")

highest_category = category_expenses.idxmax()
highest_category_amount = category_expenses.max()

highest_month = monthly_expenses.idxmax()
highest_month_amount = monthly_expenses.max()

col1, col2 = st.columns(2)

with col1:
    st.info(
        f"**Highest Spending Category:** {highest_category} "
        f"(₹{highest_category_amount:,.0f})"
    )

with col2:
    st.info(
        f"**Highest Spending Month:** {highest_month} "
        f"(₹{highest_month_amount:,.0f})"
    )

if highest_category_amount > total_expenses * 0.30:
    st.warning(
        f"Suggestion: Consider reviewing your spending on "
        f"{highest_category} to identify possible savings."
    )
else:
    st.success("Your spending is reasonably distributed across categories.")

# ==========================================
# TRANSACTION DATA
# ==========================================

st.divider()

st.subheader("📄 All Transactions")

st.dataframe(
    data.drop(columns=["Anomaly"], errors="ignore"),
    use_container_width=True
)

st.download_button(
    label="Download Transaction Data",
    data=data.drop(columns=["Anomaly"], errors="ignore").to_csv(index=False),
    file_name="financial_transactions.csv",
    mime="text/csv"
)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center>AI Financial Intelligence System | College Project</center>",
    unsafe_allow_html=True
)
