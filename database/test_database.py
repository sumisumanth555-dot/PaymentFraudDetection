
from db import initialize_database, get_transaction_count

initialize_database()

print("FraudShield database initialized successfully!")

print("Current transaction records:", get_transaction_count())