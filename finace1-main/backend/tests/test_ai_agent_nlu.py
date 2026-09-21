import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from backend.database.session import Base
from backend.models import User, Income, Expense, Investment, Loan, CreditCard, ChatHistory
from backend.api.routers.ai_router import parse_nlu_intent_and_entities, process_ai_agent_command, IntentCategory

# Setup In-Memory SQLite Engine for Testing
TEST_DATABASE_URL = "sqlite:///:memory:"
engine = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

@pytest.fixture
def db_session():
    connection = engine.connect()
    transaction = connection.begin()
    session = TestingSessionLocal(bind=connection)
    yield session
    session.close()
    transaction.rollback()
    connection.close()

@pytest.fixture
def test_user(db_session):
    user = User(
        email="testagent36@example.com",
        hashed_password="hashed_test_password",
        full_name="Karthik"
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user

# =====================================================================
# GENERAL QUESTIONS (1-12)
# =====================================================================

def test_01_improve_health_insurance():
    nlu = parse_nlu_intent_and_entities("how can I improve my health insurance?")
    assert nlu.intent == IntentCategory.INSURANCE_ADVICE
    assert nlu.is_personal is False

def test_02_improve_financial_health():
    nlu = parse_nlu_intent_and_entities("how can I improve my financial health?")
    assert nlu.intent in [IntentCategory.HEALTH_FINANCIAL_ADVICE, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_03_invest_safely():
    nlu = parse_nlu_intent_and_entities("how can I invest safely?")
    assert nlu.intent in [IntentCategory.INVESTMENT_RECOMMENDATION, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_04_medium_risk_investments():
    nlu = parse_nlu_intent_and_entities("what are medium risk investments?")
    assert nlu.intent in [IntentCategory.INVESTMENT_RECOMMENDATION, IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_05_how_credit_cards_work():
    nlu = parse_nlu_intent_and_entities("how do credit cards work?")
    assert nlu.intent == IntentCategory.CREDIT_ADVICE
    assert nlu.is_personal is False

def test_06_how_do_i_get_a_loan():
    nlu = parse_nlu_intent_and_entities("how do I get a loan?")
    assert nlu.intent == IntentCategory.LOAN_ADVICE
    assert nlu.is_personal is False

def test_07_improve_credit_score():
    nlu = parse_nlu_intent_and_entities("how can I improve my credit score?")
    assert nlu.intent == IntentCategory.CREDIT_ADVICE
    assert nlu.is_personal is False

def test_08_what_is_emi():
    nlu = parse_nlu_intent_and_entities("what is EMI?")
    assert nlu.intent in [IntentCategory.LOAN_ADVICE, IntentCategory.INVESTMENT_INFORMATION]

def test_09_compound_interest():
    nlu = parse_nlu_intent_and_entities("what is compound interest?")
    assert nlu.intent in [IntentCategory.CALCULATION_QUESTION, IntentCategory.INVESTMENT_INFORMATION]

def test_10_what_is_tds():
    nlu = parse_nlu_intent_and_entities("what is TDS?")
    assert nlu.intent in [IntentCategory.TAX_ADVICE, IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE]

def test_11_what_is_ytm():
    nlu = parse_nlu_intent_and_entities("what is YTM?")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE]

def test_12_difference_fd_and_bonds():
    nlu = parse_nlu_intent_and_entities("what is the difference between FD and bonds?")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE]

# =====================================================================
# TYPO TOLERANCE TESTS (13-16)
# =====================================================================

def test_13_typo_helath_insurance():
    nlu = parse_nlu_intent_and_entities("how to improve my helath insurance?")
    assert nlu.intent == IntentCategory.INSURANCE_ADVICE
    assert nlu.is_personal is False

def test_14_typo_helath_security():
    nlu = parse_nlu_intent_and_entities("how to improve my helath security?")
    assert nlu.intent in [IntentCategory.INSURANCE_ADVICE, IntentCategory.HEALTH_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_15_typo_safe_investmant():
    nlu = parse_nlu_intent_and_entities("safe investmant?")
    assert nlu.intent in [IntentCategory.INVESTMENT_RECOMMENDATION, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_16_typo_imprve_crdit_score():
    nlu = parse_nlu_intent_and_entities("how to imprve my crdit score?")
    assert nlu.intent == IntentCategory.CREDIT_ADVICE
    assert nlu.is_personal is False

# =====================================================================
# MATHEMATICAL CALCULATIONS (17-19)
# =====================================================================

def test_17_calculate_percentage_1():
    nlu = parse_nlu_intent_and_entities("calculate 10.5% of 452000")
    assert nlu.intent == IntentCategory.CALCULATION_QUESTION
    _, reply, done = process_ai_agent_command("calculate 10.5% of 452000", None, None, {})
    assert "47,460" in reply
    assert done is False

def test_18_calculate_percentage_2():
    nlu = parse_nlu_intent_and_entities("what is 20% of 50000?")
    assert nlu.intent == IntentCategory.CALCULATION_QUESTION
    _, reply, done = process_ai_agent_command("what is 20% of 50000?", None, None, {})
    assert "10,000" in reply
    assert done is False

def test_19_calculate_emi():
    nlu = parse_nlu_intent_and_entities("calculate EMI for a 5 lakh loan")
    assert nlu.intent == IntentCategory.CALCULATION_QUESTION
    _, reply, done = process_ai_agent_command("calculate EMI for a 5 lakh loan", None, None, {})
    assert "EMI" in reply
    assert done is False

# =====================================================================
# PERSONAL FINANCIAL DATA READS (20-25)
# =====================================================================

def test_20_what_is_my_salary():
    nlu = parse_nlu_intent_and_entities("what is my salary?")
    assert nlu.intent == IntentCategory.READ_FINANCIAL_DATA
    assert nlu.domain == "INCOME"
    assert nlu.is_personal is True

def test_21_show_my_investments():
    nlu = parse_nlu_intent_and_entities("show my investments")
    assert nlu.intent == IntentCategory.READ_FINANCIAL_DATA
    assert nlu.domain == "INVESTMENT"
    assert nlu.is_personal is True

def test_22_show_my_mutual_fund_status():
    nlu = parse_nlu_intent_and_entities("show my mutual fund status")
    assert nlu.intent == IntentCategory.READ_FINANCIAL_DATA
    assert nlu.domain == "INVESTMENT"
    assert nlu.entity_type == "MUTUAL_FUND"

def test_23_what_is_my_credit_score():
    nlu = parse_nlu_intent_and_entities("what is my credit score?")
    assert nlu.intent == IntentCategory.CREDIT_SCORE_QUERY
    assert nlu.is_personal is True

def test_24_what_loans_do_i_have():
    nlu = parse_nlu_intent_and_entities("what loans do I have?")
    assert nlu.intent == IntentCategory.READ_FINANCIAL_DATA
    assert nlu.domain == "LOAN"

def test_25_give_me_my_financial_summary():
    nlu = parse_nlu_intent_and_entities("give me my financial summary")
    assert nlu.intent in [IntentCategory.FINANCIAL_SUMMARY, IntentCategory.READ_FINANCIAL_DATA]

# =====================================================================
# FINANCIAL ACTIONS / DB MUTATIONS (26-33)
# =====================================================================

def test_26_add_mutual_funds():
    nlu = parse_nlu_intent_and_entities("add 50000 to mutual funds")
    assert nlu.intent == IntentCategory.CREATE_FINANCIAL_DATA
    assert nlu.domain == "INVESTMENT"
    assert nlu.amount == 50000.0

def test_27_add_stocks():
    nlu = parse_nlu_intent_and_entities("add 10000 to stocks")
    assert nlu.intent == IntentCategory.CREATE_FINANCIAL_DATA
    assert nlu.domain == "INVESTMENT"
    assert nlu.amount == 10000.0

def test_28_remove_mutual_funds():
    nlu = parse_nlu_intent_and_entities("remove 20000 from mutual funds")
    assert nlu.intent == IntentCategory.DELETE_FINANCIAL_DATA
    assert nlu.amount == 20000.0
    assert nlu.is_partial is True

def test_29_delete_mutual_fund_investment():
    nlu = parse_nlu_intent_and_entities("delete my mutual fund investment")
    assert nlu.intent == IntentCategory.DELETE_FINANCIAL_DATA
    assert nlu.domain == "INVESTMENT"

def test_30_add_salary():
    nlu = parse_nlu_intent_and_entities("add 10000 to my salary")
    assert nlu.intent == IntentCategory.CREATE_FINANCIAL_DATA
    assert nlu.domain == "INCOME"

def test_31_delete_income():
    nlu = parse_nlu_intent_and_entities("delete my 10000 income")
    assert nlu.intent == IntentCategory.DELETE_FINANCIAL_DATA
    assert nlu.domain == "INCOME"

def test_32_add_groceries():
    nlu = parse_nlu_intent_and_entities("add 2000 groceries")
    assert nlu.intent == IntentCategory.CREATE_FINANCIAL_DATA
    assert nlu.domain == "EXPENSE"
    assert nlu.amount == 2000.0

def test_33_remove_grocery_expense():
    nlu = parse_nlu_intent_and_entities("remove my grocery expense")
    assert nlu.intent == IntentCategory.DELETE_FINANCIAL_DATA
    assert nlu.domain == "EXPENSE"

# =====================================================================
# CONTEXT, PERSONALIZED & MIXED TESTS (34-36)
# =====================================================================

def test_34_context_sequential_crud(db_session, test_user):
    user_context = {"user_name": test_user.full_name}
    
    # 1. Add ₹50,000 Mutual Funds
    _, _, done1 = process_ai_agent_command("add 50000 to mutual funds", test_user, db_session, user_context)
    assert done1 is True

    # 2. Add ₹10,000 Stocks
    _, _, done2 = process_ai_agent_command("add 10000 to stocks", test_user, db_session, user_context)
    assert done2 is True

    # 3. Remove ₹20,000 from mutual funds
    _, reply3, done3 = process_ai_agent_command("remove 20000 from the mutual funds", test_user, db_session, user_context)
    assert done3 is True
    assert "30,000" in reply3

    # 4. Check status
    _, reply4, _ = process_ai_agent_command("show my investments", test_user, db_session, user_context)
    assert "Mutual Funds" in reply4
    assert "30,000" in reply4
    assert "10,000" in reply4

def test_35_personalized_advice():
    nlu = parse_nlu_intent_and_entities("based on my investments, what should I change?")
    assert nlu.intent == IntentCategory.PERSONALIZED_ADVICE
    assert nlu.is_personal is True

def test_36_mixed_affordability_question():
    nlu = parse_nlu_intent_and_entities("I earn 50000 and have a 5 lakh loan. Can I afford another loan?")
    assert nlu.intent in [IntentCategory.PERSONALIZED_ADVICE, IntentCategory.LOAN_ADVICE, IntentCategory.GENERAL_FINANCIAL_ADVICE]

# =====================================================================
# PRODUCT LISTS & COMPARISON ENGINE TESTS (37-42)
# =====================================================================

def test_37_list_of_stocks():
    nlu = parse_nlu_intent_and_entities("Give me a list of stocks")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE, IntentCategory.INVESTMENT_RECOMMENDATION]
    assert nlu.is_personal is False

def test_38_list_of_mutual_funds():
    nlu = parse_nlu_intent_and_entities("List some mutual funds")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE, IntentCategory.INVESTMENT_RECOMMENDATION]
    assert nlu.is_personal is False

def test_39_list_of_fd_banks():
    nlu = parse_nlu_intent_and_entities("Give me a list of safe FD banks")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE, IntentCategory.INVESTMENT_RECOMMENDATION]
    assert nlu.is_personal is False

def test_40_list_of_health_insurance():
    nlu = parse_nlu_intent_and_entities("List health insurance companies")
    assert nlu.intent in [IntentCategory.INSURANCE_ADVICE, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_41_credit_card_vs_debit_card():
    nlu = parse_nlu_intent_and_entities("Credit card vs debit card?")
    assert nlu.intent in [IntentCategory.CREDIT_ADVICE, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_42_specific_stock_query():
    nlu = parse_nlu_intent_and_entities("Tell me about Reliance")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_43_show_me_some_safer_stocks():
    nlu = parse_nlu_intent_and_entities("show me some safer stocks")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE, IntentCategory.INVESTMENT_RECOMMENDATION]
    assert nlu.is_personal is False

def test_44_show_me_some_etfs():
    nlu = parse_nlu_intent_and_entities("show me some ETFs")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE, IntentCategory.INVESTMENT_RECOMMENDATION]
    assert nlu.is_personal is False

def test_45_show_me_some_bonds():
    nlu = parse_nlu_intent_and_entities("show me some bonds")
    assert nlu.intent in [IntentCategory.INVESTMENT_INFORMATION, IntentCategory.GENERAL_FINANCIAL_ADVICE, IntentCategory.INVESTMENT_RECOMMENDATION]
    assert nlu.is_personal is False

def test_46_show_me_some_health_insurance():
    nlu = parse_nlu_intent_and_entities("show me some health insurance")
    assert nlu.intent in [IntentCategory.INSURANCE_ADVICE, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_47_show_me_some_credit_cards():
    nlu = parse_nlu_intent_and_entities("show me some credit cards")
    assert nlu.intent in [IntentCategory.CREDIT_ADVICE, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False

def test_48_show_me_some_personal_loans():
    nlu = parse_nlu_intent_and_entities("show me some personal loan providers")
    assert nlu.intent in [IntentCategory.LOAN_ADVICE, IntentCategory.GENERAL_FINANCIAL_ADVICE]
    assert nlu.is_personal is False
