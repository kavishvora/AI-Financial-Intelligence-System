
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
print("\n" + "=" * 55)
print("       AI FINANCIAL INTELLIGENCE SYSTEM")
print("=" * 55)
print(" Smart Expense Analysis | Anomaly Detection")
print("        Monthly Spending Prediction")
print("=" * 55)
# Load transaction dataset
data = pd.read_csv("transactions.csv")
print("Total transactions loaded:", len(data))

# Convert Date column into date format
data["Date"] = pd.to_datetime(data["Date"])

# Financial calculations
total_expenses = data["Amount"].sum()
average_expense = data["Amount"].mean()
highest_expense = data["Amount"].max()
lowest_expense = data["Amount"].min()
total_transactions = len(data)

# Category-wise spending
category_expenses = data.groupby("Category")["Amount"].sum()

# Display financial report
print("\n================================")
print("       FINANCIAL REPORT")
print("================================")

print("Total Expenses: ₹", total_expenses)
print("Average Expense: ₹", round(average_expense, 2))
print("Highest Expense: ₹", highest_expense)
print("Lowest Expense: ₹", lowest_expense)
print("Total Transactions:", total_transactions)

print("\n===== CATEGORY-WISE EXPENSES =====")
print(category_expenses)

# Additional NumPy calculation
expense_array = np.array(data["Amount"])

print("\n===== NUMPY ANALYSIS =====")
print("Standard Deviation:", round(np.std(expense_array), 2))

import matplotlib.pyplot as plt

# Prepare category-wise expenses
category_expenses = data.groupby("Category")["Amount"].sum()

# =================================
# GRAPH 1: PIE CHART
# =================================

plt.figure(figsize=(7, 7))

plt.pie(
    category_expenses,
    labels=category_expenses.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Category-wise Expense Distribution")

plt.show()


# =================================
# GRAPH 2: BAR CHART
# =================================

plt.figure(figsize=(8, 5))

plt.bar(
    category_expenses.index,
    category_expenses.values
)

plt.title("Expenses by Category")
plt.xlabel("Expense Categories")
plt.ylabel("Amount (INR)")

plt.tight_layout()
plt.show()


# =================================
# GRAPH 3: LINE CHART
# =================================

daily_expenses = data.groupby("Date")["Amount"].sum()

plt.figure(figsize=(10, 5))

plt.plot(
    daily_expenses.index,
    daily_expenses.values,
    marker="o"
)

plt.title("Daily Spending Trend")
plt.xlabel("Date")
plt.ylabel("Amount (INR)")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ==========================================
# STEP 8: UNUSUAL EXPENSE DETECTION
# ==========================================

from sklearn.ensemble import IsolationForest

# Select transaction amounts for ML
expense_data = data[["Amount"]]

# Create Isolation Forest model
model = IsolationForest(
    contamination=0.1,
    random_state=42
)

# Train model and detect unusual expenses
data["Anomaly"] = model.fit_predict(expense_data)


# Filter unusual transactions
unusual_expenses = data[data["Anomaly"] == -1]

# Display AI anomaly report
print("\n===== AI ANOMALY REPORT =====")

for index, row in unusual_expenses.iterrows():

    print("\nUnusual Transaction Found!")

    print("Date:", row["Date"])
    print("Category:", row["Category"])
    print("Description:", row["Description"])
    print("Amount: ₹", row["Amount"])

print("\nTotal Unusual Expenses:", len(unusual_expenses))
# ==========================================
# STEP 9: MONTHLY EXPENSE PREDICTION
# ==========================================

# Convert dates into monthly periods
data["Month"] = data["Date"].dt.to_period("M")

# Calculate total expenses for each month
monthly_expenses = data.groupby("Month")["Amount"].sum()

# Prepare data for Linear Regression
# Exclude January because its spending is unusually high
training_expenses = monthly_expenses.iloc[1:]

X = np.arange(1, len(training_expenses) + 1).reshape(-1, 1)
y = training_expenses.values

# Create and train the model
regression_model = LinearRegression()
regression_model.fit(X, y)

# Predict expenses for the next month
next_month = np.array([[len(training_expenses) + 1]])
predicted_expense = regression_model.predict(next_month)

# Display prediction report
print("\n================================")
print("     MONTHLY EXPENSE PREDICTION")
print("================================")

print("\nMonthly Expenses:")
print(monthly_expenses)

print(
    "\nPredicted Expenses for July 2026: ₹",
    round(predicted_expense[0], 2)
)

# ==========================================
# STEP 10: AI FINANCIAL INSIGHTS
# ==========================================

print("\n================================")
print("       AI FINANCIAL INSIGHTS")
print("================================")

# Find the highest spending category
highest_category = category_expenses.idxmax()
highest_category_amount = category_expenses.max()

print("\n1. Highest Spending Category:")
print(highest_category, "- ₹", highest_category_amount)

# Find the month with the highest expenses
highest_month = monthly_expenses.idxmax()
highest_month_amount = monthly_expenses.max()

print("\n2. Highest Spending Month:")
print(highest_month, "- ₹", highest_month_amount)

# Calculate total expenses across all months
total_spending = data["Amount"].sum()

print("\n3. Total Spending:")
print("₹", total_spending)

# Generate a saving suggestion
print("\n4. Financial Suggestion:")

if highest_category_amount > total_spending * 0.30:
    print(
        "You are spending a large amount on",
        highest_category,
        ". Try reducing expenses in this category."
    )
else:
    print("Your spending is reasonably distributed across categories.")

# Compare actual spending with predicted spending
print("\n5. July Expense Prediction:")
print("Expected expense: ₹", round(predicted_expense[0], 2))

print("\n" + "=" * 55)
print("       THANK YOU FOR USING OUR SYSTEM")
print("=" * 55)
print(" Project: AI Financial Intelligence System")
print(" Developed for: College Project Submission")
print("=" * 55)
