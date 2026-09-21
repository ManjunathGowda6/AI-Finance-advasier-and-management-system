import re
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.database.session import get_db
from backend.middleware.auth import get_current_user
from backend.models import (
    User, Income, Expense, Investment, Loan, HealthSecurity,
    Goal, Budget, CreditScore, ChatHistory, Document, CreditCard
)
from backend.schemas.all_schemas import ChatRequest, ChatResponse
from backend.business_logic.calculator import FinancialCalculator
from backend.ai.gemini_service import gemini_service
from backend.utils.logger import error_logger, ai_logger

router = APIRouter(prefix="/ai", tags=["AI Financial Agent"])

def extract_amount_from_text(msg: str) -> Optional[float]:
    """
    Extract monetary amounts from text supporting INR formats:
    - 5 lakh / 5 lakhs / 5 lac -> 500,000
    - 1.5 crore / 1.5 cr -> 15,000,000
    - 50k / 10k / 20k -> 50,000 / 10,000 / 20,000
    - ₹10,000 / 10000 / rs 10000 -> 10,000
    """
    msg_lower = (msg or "").lower()
    
    crore_match = re.search(r'([\d,]+(?:\.\d+)?)\s*(?:crores?|cr\b)', msg_lower)
    if crore_match:
        try:
            val = float(crore_match.group(1).replace(',', ''))
            return val * 10000000.0
        except ValueError:
            pass

    lakh_match = re.search(r'([\d,]+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l\b)', msg_lower)
    if lakh_match:
        try:
            val = float(lakh_match.group(1).replace(',', ''))
            return val * 100000.0
        except ValueError:
            pass

    k_match = re.search(r'([\d,]+(?:\.\d+)?)\s*k\b', msg_lower)
    if k_match:
        try:
            val = float(k_match.group(1).replace(',', ''))
            return val * 1000.0
        except ValueError:
            pass

    std_match = re.search(r'(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d{1,2})?)', msg_lower)
    if std_match:
        try:
            val = float(std_match.group(1).replace(',', ''))
            if val > 0:
                return val
        except ValueError:
            pass
            
    return None

def resolve_math_calculation(msg: str) -> Optional[str]:
    """
    Financial Mathematics & Percentage Calculation Solver.
    Accurately solves percentages, interest, compounding, and loan EMIs.
    """
    msg_clean = (msg or "").strip()
    msg_lower = msg_clean.lower()

    # 1. Percentage of amount: e.g. "calculate 10.5% of 452000", "what is 20% of 50000"
    pct_match = re.search(r'([\d\.]+)\s*%\s*(?:of)\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)', msg_lower)
    if not pct_match:
        pct_match = re.search(r'(?:calculate|what is)?\s*([\d\.]+)\s*percent(?:age)?\s*of\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)', msg_lower)
    
    if pct_match:
        try:
            pct = float(pct_match.group(1))
            val = float(pct_match.group(2).replace(',', ''))
            res = (pct / 100.0) * val
            return (
                f"### 🧮 Financial Calculation Result\n\n"
                f"• **Percentage**: {pct}%\n"
                f"• **Base Amount**: ₹{val:,.2f}\n"
                f"• **Calculated Value**: **₹{res:,.2f}**\n\n"
                f"*Formula: ({pct} / 100) × ₹{val:,.2f} = ₹{res:,.2f}*"
            )
        except Exception:
            pass

    # 2. Simple Interest / Annual Yield: e.g. "I have 50000 at 10% interest, how much interest will I get?"
    si_match = re.search(r'([\d,]+)\s*(?:at|@)\s*([\d\.]+)\s*%\s*interest', msg_lower)
    if si_match:
        try:
            principal = float(si_match.group(1).replace(',', ''))
            rate = float(si_match.group(2))
            annual_interest = (rate / 100.0) * principal
            ci_1yr = principal + annual_interest
            return (
                f"### 🧮 Interest Calculation Analysis\n\n"
                f"• **Principal Amount**: ₹{principal:,.2f}\n"
                f"• **Annual Interest Rate**: {rate}% p.a.\n"
                f"• **1-Year Interest Earned**: **₹{annual_interest:,.2f}**\n"
                f"• **Total Value After 1 Year**: **₹{ci_1yr:,.2f}**\n\n"
                f"💡 *Note: Simple interest yields ₹{annual_interest:,.2f} per year. Compound interest accumulates additional returns on previously earned interest over multiple years.*"
            )
        except Exception:
            pass

    # 3. Loan EMI calculation for specified amount: e.g. "how much EMI will I pay for a 5 lakh loan?"
    if "emi" in msg_lower and any(w in msg_lower for w in ["pay for", "for a", "loan", "how much", "calculate"]):
        amt = extract_amount_from_text(msg_clean)
        if amt and amt > 0:
            rate = 10.5
            tenure = 36 # 3 years
            emi_res = FinancialCalculator.calculate_emi(amt, rate, tenure)
            return (
                f"### 🏦 Estimated Loan EMI Calculation\n\n"
                f"• **Loan Principal**: ₹{amt:,.2f}\n"
                f"• **Assumed Interest Rate**: {rate}% p.a.\n"
                f"• **Tenure**: {tenure} months (3 years)\n"
                f"• **Monthly EMI**: **₹{emi_res['emi']:,.2f}/month**\n"
                f"• **Total Interest Payable**: ₹{emi_res['total_interest']:,.2f}\n"
                f"• **Total Payment**: ₹{emi_res['total_payment']:,.2f}"
            )

    return None

class IntentCategory:
    CREATE_FINANCIAL_DATA = "CREATE_FINANCIAL_DATA"
    UPDATE_FINANCIAL_DATA = "UPDATE_FINANCIAL_DATA"
    DELETE_FINANCIAL_DATA = "DELETE_FINANCIAL_DATA"
    READ_FINANCIAL_DATA = "READ_FINANCIAL_DATA"
    CREDIT_SCORE_QUERY = "CREDIT_SCORE_QUERY"
    FINANCIAL_SUMMARY = "FINANCIAL_SUMMARY"
    GREETING = "GREETING"
    
    INVESTMENT_RECOMMENDATION = "INVESTMENT_RECOMMENDATION"
    INVESTMENT_INFORMATION = "INVESTMENT_INFORMATION"
    LOAN_ADVICE = "LOAN_ADVICE"
    CREDIT_ADVICE = "CREDIT_ADVICE"
    INSURANCE_ADVICE = "INSURANCE_ADVICE"
    HEALTH_FINANCIAL_ADVICE = "HEALTH_FINANCIAL_ADVICE"
    BUDGET_ADVICE = "BUDGET_ADVICE"
    SAVINGS_ADVICE = "SAVINGS_ADVICE"
    TAX_ADVICE = "TAX_ADVICE"
    GENERAL_FINANCIAL_ADVICE = "GENERAL_FINANCIAL_ADVICE"
    PERSONALIZED_ADVICE = "PERSONALIZED_ADVICE"
    
    CALCULATION_QUESTION = "CALCULATION_QUESTION"
    GENERAL_CONVERSATION = "GENERAL_CONVERSATION"
    FOLLOW_UP = "FOLLOW_UP"

class FinancialNLU:
    def __init__(
        self,
        intent: str,
        domain: str,
        entity_type: str,
        amount: Optional[float] = None,
        is_partial: bool = False,
        reference: Optional[str] = None,
        risk_preference: Optional[str] = None,
        income_preference: Optional[str] = None,
        is_personal: bool = False
    ):
        self.intent = intent
        self.domain = domain
        self.entity_type = entity_type
        self.amount = amount
        self.is_partial = is_partial
        self.reference = reference
        self.risk_preference = risk_preference
        self.income_preference = income_preference
        self.is_personal = is_personal

def parse_nlu_intent_and_entities(msg: str, history: List[Dict[str, str]] = None) -> FinancialNLU:
    """
    Central AI Natural Language Understanding (NLU) Classifier.
    Evaluates COMPLETE sentence intention using word boundaries to classify into:
    A. Action / Task (Create, Update, Delete in DB)
    B. Personal Financial Data Query (Read user's DB)
    C. General Financial Question / Advice (Gemini AI explanation)
    D. Personalized Financial Advice (User DB context + Gemini analysis)
    E. Mathematics / Calculation Question
    F. General Conversation / Greeting
    """
    msg_clean = (msg or "").strip()
    msg_lower = msg_clean.lower()
    amount = extract_amount_from_text(msg_clean)

    # 1. History & Reference Context
    recent_history_text = ""
    if history and len(history) > 0:
        recent_history_text = " ".join([h.get("message", "").lower() for h in history[-4:]])

    has_ref_that = any(kw in msg_lower for kw in ['that', 'this', 'it', 'the one'])
    has_ref_last = any(kw in msg_lower for kw in ['last', 'previous', 'just added', 'just created', 'recent', 'latest', 'earlier', 'i just added', 'one i just added'])
    reference = "THAT" if has_ref_that else ("JUST_ADDED" if ("just added" in msg_lower or "i just added" in msg_lower) else ("LAST" if has_ref_last else None))

    # 2. Advice vs Personal DB Query Detection (with Typo Support)
    is_advice_query = any(k in msg_lower for k in [
        'how to improve', 'how can i improve', 'how to increase', 'ways to improve', 'how to boost',
        'how to get', 'how can i get', 'how do i get', 'how do credit cards work', 'how to reduce',
        'how to imprve', 'imprve'
    ])

    # Direct Personal Query Triggers ("what is my...", "show my...", "how much is my...", "what loans do i have")
    personal_query_triggers = [
        'what is my', "what's my", 'show my', 'how much is my', 'how much did i', 'how much have i',
        'how much i', 'my balance', 'my status', 'my portfolio', 'my salary', 'my credit score',
        'my loans', 'my debt', 'my income', 'my expenses', 'my expense', 'my investments',
        'what loans do i have', 'what loans', 'loans do i have', 'give me my financial summary',
        'my financial summary', 'financial summary'
    ]
    is_personal_query = any(pqt in msg_lower for pqt in personal_query_triggers) and not is_advice_query

    # 3. General Question Triggers (with Typo Support)
    general_question_starters = [
        'how to', 'how can i', 'how do i', 'how do', 'how does', 'explain', 'difference between',
        'which is better', 'which is safer', 'ways to', 'where to', 'options for', 'best way to',
        'best investment', 'safe investments', 'medium risk investments', 'thinking about',
        'how can i improve', 'how to improve', 'how to reduce', 'how to calculate',
        'what is an', 'what is a', 'what are', 'what is emi', 'what is compound', 'what is tds', 'what is ytm',
        'safe investmant', 'helath'
    ]
    is_general_question = any(qs in msg_lower for qs in general_question_starters) and not is_personal_query

    # 4. Personal Ownership Signals
    is_personal = is_personal_query or (any(pk in msg_lower for pk in ['my', 'i have', 'i invested', 'i added', 'i paid', 'i spent', 'i got', 'i received']) and not is_general_question)

    # 5. Precise Action Verbs using Word Boundaries (Avoid substring mismatches like 'edit' in 'credit')
    has_delete = bool(re.search(r'\b(delete|remove|drop|cancel|undo|clear|take\s+out|erase|get\s+rid\s+of|withdraw)\b', msg_lower))
    has_create = bool(re.search(r'\b(add|put|record|enter|include|bought|spent|received|got|took|taken|create|earned|paid)\b', msg_lower))
    has_update = bool(re.search(r'\b(change\s+salary|change\s+income|change\s+my|update\s+salary|update\s+income|update\s+my|modify|edit\s+salary|edit\s+income|adjust|increase\s+salary|decrease\s+salary|set\s+salary|set\s+income)\b', msg_lower))
    has_read = bool(re.search(r'\b(show|display|tell|give|check|view|see|status|balance|amount|total|holding|holdings|value|list)\b', msg_lower))

    # 6. Risk & Return Characteristics
    has_low_risk = any(kw in msg_lower for kw in ['low risk', 'safe investment', 'safe investments', 'safe', 'safety', 'capital safety', 'lowest risk', 'risk-free', 'safe investmant'])
    has_medium_risk = any(kw in msg_lower for kw in ['medium risk', 'moderate risk', 'balanced risk', 'moderate'])
    has_high_risk = any(kw in msg_lower for kw in ['high risk', 'aggressive', 'high volatility'])

    has_medium_income = any(kw in msg_lower for kw in ['medium income', 'moderate income', 'regular income', 'stable income', 'medium return', 'moderate return', 'good return', 'stable return', 'dividend yield', 'passive income', 'yield'])
    has_high_return = any(kw in msg_lower for kw in ['high return', 'maximum growth', 'high yield'])

    risk_pref = "LOW" if has_low_risk else ("MEDIUM" if has_medium_risk else ("HIGH" if has_high_risk else None))
    income_pref = "MEDIUM" if has_medium_income else ("HIGH" if has_high_return else None)

    # 7. Entity & Domain Extraction (with Typo Support)
    mf_kw = ['mutual fund', 'mutual funds', 'mutualfund', 'mutualfunds', 'mutrualfund', 'mutal fund', 'mutul fund', 'mf', 'm.f.', 'sip']
    stock_kw = ['stock', 'stocks', 'share', 'shares', 'equity', 'equities', 'investmant', 'investmants']
    etf_kw = ['etf', 'etfs', 'exchange traded fund', 'nifty 50 etf']
    bond_kw = ['bond', 'bonds', 'sgb', 'sovereign gold bond', 'corporate bond', 'govt bond']
    fd_kw = ['fd', 'fixed deposit', 'term deposit']

    is_mf = any(k in msg_lower for k in mf_kw)
    is_stock = any(k in msg_lower for k in stock_kw)
    is_etf = any(k in msg_lower for k in etf_kw)
    is_bond = any(k in msg_lower for k in bond_kw)
    is_fd = any(k in msg_lower for k in fd_kw)
    is_inv_general = any(k in msg_lower for k in ['invest', 'investment', 'investments', 'invesment', 'investement', 'portfolio', 'holding', 'holdings', 'investmant'])

    loan_kw = ['loan', 'loans', 'borrow', 'mortgage', 'emi', 'lender', 'debt', 'outstanding debt']
    inc_kw = ['salary', 'salaries', 'income', 'freelance', 'freelancing', 'business income', 'rental', 'earnings', 'paycheck', 'wage', 'money in', 'money came in']
    exp_kw = ['expense', 'expenses', 'spent', 'spend', 'spending', 'spends', 'bought', 'grocery', 'groceries', 'food', 'bills', 'recharge', 'shopping', 'petrol', 'fuel', 'rent', 'dinner', 'money out']
    cs_kw = ['credit score', 'cibil score', 'cibil', 'credit rating', 'crdit score', 'crdit']
    credit_card_kw = ['credit card', 'card limit', 'credit limit', 'card balance']
    insurance_kw = ['health insurance', 'medical insurance', 'life insurance', 'term insurance', 'insurance policy', 'insurance', 'helath insurance', 'helath security', 'health security']

    domain = "UNKNOWN"
    entity_type = "UNKNOWN"

    if any(k in msg_lower for k in cs_kw):
        domain = "CREDIT_SCORE"
        entity_type = "CREDIT_SCORE"
    elif any(k in msg_lower for k in credit_card_kw):
        domain = "CREDIT"
        entity_type = "CREDIT_CARD"
    elif any(k in msg_lower for k in insurance_kw):
        domain = "INSURANCE"
        entity_type = "HEALTH_SECURITY"
    elif is_mf:
        domain = "INVESTMENT"
        entity_type = "MUTUAL_FUND"
    elif is_stock:
        domain = "INVESTMENT"
        entity_type = "STOCKS"
    elif is_etf:
        domain = "INVESTMENT"
        entity_type = "ETF"
    elif is_bond:
        domain = "INVESTMENT"
        entity_type = "BONDS"
    elif is_fd:
        domain = "INVESTMENT"
        entity_type = "FD"
    elif is_inv_general:
        domain = "INVESTMENT"
        entity_type = "ALL"
    elif any(k in msg_lower for k in loan_kw):
        domain = "LOAN"
        entity_type = "ALL"
    elif any(k in msg_lower for k in inc_kw) and not (is_inv_general and "medium income" in msg_lower):
        domain = "INCOME"
        entity_type = "SALARY" if "salary" in msg_lower else "ALL"
    elif any(k in msg_lower for k in exp_kw):
        domain = "EXPENSE"
        entity_type = "GROCERIES" if "grocer" in msg_lower else ("FOOD" if "food" in msg_lower else "ALL")

    # Context Memory Resolution for Pronouns ("that", "this", "it", "last", "the mutual funds")
    if (domain == "UNKNOWN" or entity_type == "ALL") and reference and recent_history_text:
        if any(k in recent_history_text for k in mf_kw):
            domain = "INVESTMENT"
            entity_type = "MUTUAL_FUND"
        elif any(k in recent_history_text for k in stock_kw):
            domain = "INVESTMENT"
            entity_type = "STOCKS"
        elif any(k in recent_history_text for k in ['invest', 'investment']):
            domain = "INVESTMENT"
            entity_type = "ALL"
        elif any(k in recent_history_text for k in loan_kw):
            domain = "LOAN"
            entity_type = "ALL"
        elif any(k in recent_history_text for k in exp_kw):
            domain = "EXPENSE"
            entity_type = "ALL"
        elif any(k in recent_history_text for k in inc_kw):
            domain = "INCOME"
            entity_type = "ALL"

    # 8. Greeting
    if msg_lower in ['hi', 'hello', 'hey', 'hi there', 'greetings', 'who are you', 'help', 'start', 'good morning', 'good evening']:
        return FinancialNLU(IntentCategory.GREETING, "DASHBOARD", "ALL", amount, False, reference, None, None, True)

    # 9. Action Intents (CREATE, UPDATE, DELETE)
    if has_delete:
        is_partial = False
        if amount and amount > 0 and domain == "INVESTMENT":
            if any(w in msg_lower for w in ['from', 'out of', 'withdraw', 'reduce', 'take out']):
                is_partial = True
        return FinancialNLU(IntentCategory.DELETE_FINANCIAL_DATA, domain, entity_type, amount, is_partial, reference, risk_pref, income_pref, True)

    if has_create and (amount or domain in ["INCOME", "EXPENSE", "LOAN", "INVESTMENT"]):
        return FinancialNLU(IntentCategory.CREATE_FINANCIAL_DATA, domain, entity_type, amount, False, reference, risk_pref, income_pref, True)

    if has_update and (amount or domain in ["INCOME", "EXPENSE", "LOAN", "INVESTMENT", "CREDIT"]):
        return FinancialNLU(IntentCategory.UPDATE_FINANCIAL_DATA, domain, entity_type, amount, False, reference, risk_pref, income_pref, True)

    # 10. Math & Calculation Questions
    is_math_query = (
        "calculate" in msg_lower or
        "%" in msg_lower or
        "percent" in msg_lower or
        ("interest" in msg_lower and any(w in msg_lower for w in ["how much", "what is", "get", "earn", "yield"])) or
        ("emi" in msg_lower and any(w in msg_lower for w in ["calculate", "how much", "pay for", "for a"])) or
        "compound interest" in msg_lower or
        "simple interest" in msg_lower
    )
    if is_math_query and not is_personal_query and not has_create and not has_delete:
        return FinancialNLU(IntentCategory.CALCULATION_QUESTION, "CALCULATION", "ALL", amount, False, reference, risk_pref, income_pref, False)

    # 11. Personalized Advice Request ("based on my investments, what should I change?")
    if ("based on my" in msg_lower or "given my" in msg_lower) or (is_personal_query and any(w in msg_lower for w in ["should i", "recommend", "change", "what to", "advice", "can i afford"])):
        return FinancialNLU(IntentCategory.PERSONALIZED_ADVICE, domain, entity_type, amount, False, reference, risk_pref, income_pref, True)

    # 12. Personal Financial Data Query ("what is my salary?", "show my investments", "what is my credit score?", "give me my financial summary")
    if is_personal_query:
        if "financial summary" in msg_lower:
            return FinancialNLU(IntentCategory.FINANCIAL_SUMMARY, "DASHBOARD", "ALL", amount, False, reference, None, None, True)
        if domain == "CREDIT_SCORE" or "credit score" in msg_lower:
            return FinancialNLU(IntentCategory.CREDIT_SCORE_QUERY, "CREDIT_SCORE", "CREDIT_SCORE", amount, False, reference, risk_pref, income_pref, True)
        return FinancialNLU(IntentCategory.READ_FINANCIAL_DATA, domain if domain != "UNKNOWN" else "INVESTMENT", entity_type, amount, False, reference, risk_pref, income_pref, True)

    # 13. General Knowledge & Advisory Questions (NO personal DB lookup)
    is_options_query = any(w in msg_lower for w in ['list', 'show me', 'give me', 'tell me about', 'options', 'examples', 'companies', 'banks', 'providers', 'some']) and not is_personal
    if is_general_question or is_options_query or (not is_personal and not has_create and not has_delete):
        if domain == "INSURANCE" or any(w in msg_lower for w in ["insurance", "health insurance", "helath"]):
            return FinancialNLU(IntentCategory.INSURANCE_ADVICE, "INSURANCE", "ALL", amount, False, reference, risk_pref, income_pref, False)
        elif "financial health" in msg_lower:
            return FinancialNLU(IntentCategory.HEALTH_FINANCIAL_ADVICE, "DASHBOARD", "ALL", amount, False, reference, risk_pref, income_pref, False)
        elif domain == "CREDIT_SCORE" or domain == "CREDIT" or any(w in msg_lower for w in ["credit", "cibil", "crdit", "card"]):
            return FinancialNLU(IntentCategory.CREDIT_ADVICE, "CREDIT", "ALL", amount, False, reference, risk_pref, income_pref, False)
        elif domain == "LOAN" or any(w in msg_lower for w in ["loan", "emi", "debt"]):
            return FinancialNLU(IntentCategory.LOAN_ADVICE, "LOAN", "ALL", amount, False, reference, risk_pref, income_pref, False)
        elif "budget" in msg_lower:
            return FinancialNLU(IntentCategory.BUDGET_ADVICE, "EXPENSE", "ALL", amount, False, reference, risk_pref, income_pref, False)
        elif "saving" in msg_lower or "emergency fund" in msg_lower:
            return FinancialNLU(IntentCategory.SAVINGS_ADVICE, "INCOME", "ALL", amount, False, reference, risk_pref, income_pref, False)
        elif "tax" in msg_lower or "tds" in msg_lower:
            return FinancialNLU(IntentCategory.TAX_ADVICE, "TAX", "ALL", amount, False, reference, risk_pref, income_pref, False)
        else:
            if any(w in msg_lower for w in ["what is", "explain", "what are", "tell me about", "list", "show me", "give me"]):
                return FinancialNLU(IntentCategory.INVESTMENT_INFORMATION, "INVESTMENT", entity_type, amount, False, reference, risk_pref, income_pref, False)
            return FinancialNLU(IntentCategory.GENERAL_FINANCIAL_ADVICE, domain if domain != "UNKNOWN" else "INVESTMENT", entity_type, amount, False, reference, risk_pref, income_pref, False)

    return FinancialNLU(IntentCategory.GENERAL_CONVERSATION, domain, entity_type, amount, False, reference, risk_pref, income_pref, is_personal)


def get_current_credit_score(current_user: User, db: Session) -> dict:
    """
    Sub-10ms READ-ONLY Retrieval Tool for Credit Score.
    Uses authoritative Python FinancialCalculator shared with Loans page.
    Directly queries database without triggering slow external API calls.
    """
    loans = db.query(Loan).filter(Loan.user_id == current_user.id).all()
    cards = db.query(CreditCard).filter(CreditCard.user_id == current_user.id).all()

    total_loans_balance = sum(l.remaining_balance for l in loans)
    total_card_balance = sum(c.current_balance for c in cards)
    total_credit_limit = sum(c.credit_limit for c in cards)
    credit_utilization_pct = (total_card_balance / total_credit_limit * 100.0) if total_credit_limit > 0 else 0.0

    credit_eval = FinancialCalculator.calculate_dynamic_credit_score(loans, cards)
    score = credit_eval["score"]
    rating = credit_eval["rating"]

    return {
        "score": score,
        "rating": rating,
        "loans_count": len(loans),
        "cards_count": len(cards),
        "total_loan_balance": total_loans_balance,
        "total_card_balance": total_card_balance,
        "credit_utilization_pct": round(credit_utilization_pct, 1)
    }


def process_ai_agent_command(user_message: str, current_user: User, db: Session, user_context: dict, history: List[Dict[str, str]] = None) -> Tuple[FinancialNLU, str, bool]:
    """
    Central AI Financial Agent Action & NLU Engine.
    Strictly performs real SQLite database operations using current_user.id.
    Handles context-aware add, update, read, and delete operations across all financial entities safely.
    Returns (nlu_object, reply_markdown, action_executed_boolean).
    """
    msg = (user_message or "").strip()
    msg_lower = msg.lower()
    nlu = parse_nlu_intent_and_entities(msg, history)
    amount = nlu.amount

    # 1. GREETING INTENT ("hi", "hello", "hey")
    if nlu.intent == IntentCategory.GREETING:
        incomes = db.query(Income).filter(Income.user_id == current_user.id).all()
        expenses = db.query(Expense).filter(Expense.user_id == current_user.id).all()
        investments = db.query(Investment).filter(Investment.user_id == current_user.id).all()
        active_loans = db.query(Loan).filter(Loan.user_id == current_user.id, Loan.status == "Active").all()
        cards = db.query(CreditCard).filter(CreditCard.user_id == current_user.id).all()

        tot_inc = sum(i.amount for i in incomes) or 0.0
        tot_exp = sum(e.amount for e in expenses) or 0.0
        tot_inv = sum(inv.current_value for inv in investments) or 0.0
        tot_debt = sum(l.remaining_balance for l in active_loans) + sum(c.current_balance for c in cards)
        monthly_emi = sum(l.emi_amount for l in active_loans)
        net_savings = max(0.0, tot_inc - tot_exp)

        cs_data = get_current_credit_score(current_user, db)
        c_score = cs_data["score"]
        user_name = current_user.full_name or "there"

        reply = (
            f"Hello {user_name}! I am your **AI Financial Agent**. 👋\n\n"
            f"💰 **Financial Snapshot (Live Database Records):**\n\n"
            f"• **Monthly Income:** ₹{tot_inc:,.2f}\n"
            f"• **Monthly Expenses:** ₹{tot_exp:,.2f}\n"
            f"• **Net Monthly Savings:** ₹{net_savings:,.2f}\n"
            f"• **Active Debt:** ₹{tot_debt:,.2f} (EMI: ₹{monthly_emi:,.2f}/mo)\n"
            f"• **Credit Score:** {c_score} / 900\n"
            f"• **Investments:** ₹{tot_inv:,.2f}\n\n"
            f"💡 *What would you like to view, add, update, or delete today?*"
        )
        return nlu, reply, False

    # 2. FINANCIAL SUMMARY INTENT ("financial summary", "how am i doing financially")
    if nlu.intent == IntentCategory.FINANCIAL_SUMMARY:
        incomes = db.query(Income).filter(Income.user_id == current_user.id).all()
        expenses = db.query(Expense).filter(Expense.user_id == current_user.id).all()
        investments = db.query(Investment).filter(Investment.user_id == current_user.id).all()
        active_loans = db.query(Loan).filter(Loan.user_id == current_user.id, Loan.status == "Active").all()
        
        tot_inc = sum(i.amount for i in incomes) or 0.0
        tot_exp = sum(e.amount for e in expenses) or 0.0
        tot_inv = sum(inv.current_value for inv in investments) or 0.0
        tot_loan = sum(l.remaining_balance for l in active_loans) or 0.0
        net_savings = max(0.0, tot_inc - tot_exp)

        cs_data = get_current_credit_score(current_user, db)
        c_score = cs_data["score"]

        reply = (
            f"📊 **Your Real-Time Central Financial Summary:**\n\n"
            f"• **Monthly Income:** ₹{tot_inc:,.2f}\n"
            f"• **Monthly Expenses:** ₹{tot_exp:,.2f}\n"
            f"• **Investments:** ₹{tot_inv:,.2f}\n"
            f"• **Outstanding Loans:** ₹{tot_loan:,.2f}\n"
            f"• **Credit Score:** {c_score} / 900\n"
            f"• **Savings (Net Cash Flow):** ₹{net_savings:,.2f}\n\n"
            f"💡 *All figures retrieved directly from your existing application modules.*"
        )
        return nlu, reply, False

    # 3. CREDIT SCORE QUERY INTENT
    if nlu.intent == IntentCategory.CREDIT_SCORE_QUERY:
        cs_data = get_current_credit_score(current_user, db)
        score_val = cs_data["score"]
        rating = cs_data["rating"]

        return nlu, (
            f"💳 **Your Current Credit Score:**\n\n"
            f"• **Credit Score:** **{score_val} / 900**\n"
            f"• **Rating:** **{rating}**\n"
            f"• **Active Loans:** {cs_data['loans_count']}\n"
            f"• **Credit Cards:** {cs_data['cards_count']}\n"
            f"• **Credit Utilization:** {cs_data['credit_utilization_pct']}%\n\n"
            f"💡 *Read directly from the existing Loans & Credit module of your application.*"
        ), False

    # 4. MATH / CALCULATION QUESTION INTENT
    if nlu.intent == IntentCategory.CALCULATION_QUESTION:
        calc_res = resolve_math_calculation(user_message)
        if calc_res:
            return nlu, calc_res, False

    # 5. READ FINANCIAL DATA INTENT
    if nlu.intent == IntentCategory.READ_FINANCIAL_DATA:
        # 5A. READ INVESTMENT DATA
        if nlu.domain == "INVESTMENT":
            query = db.query(Investment).filter(Investment.user_id == current_user.id)
            all_invs = query.all()

            if nlu.entity_type == "MUTUAL_FUND":
                matches = [i for i in all_invs if any(kw in (i.asset_type + " " + i.asset_name).lower() for kw in ['mutual fund', 'mutualfund', 'mf', 'sip'])]
                entity_label = "Mutual Fund"
            elif nlu.entity_type == "STOCKS":
                matches = [i for i in all_invs if any(kw in (i.asset_type + " " + i.asset_name).lower() for kw in ['stock', 'stocks', 'share', 'equity'])]
                entity_label = "Stock"
            elif nlu.entity_type == "ETF":
                matches = [i for i in all_invs if 'etf' in (i.asset_type + " " + i.asset_name).lower()]
                entity_label = "ETF"
            elif nlu.entity_type == "BONDS":
                matches = [i for i in all_invs if any(kw in (i.asset_type + " " + i.asset_name).lower() for kw in ['bond', 'bonds', 'sgb'])]
                entity_label = "Bond"
            elif nlu.entity_type == "FD":
                matches = [i for i in all_invs if any(kw in (i.asset_type + " " + i.asset_name).lower() for kw in ['fd', 'fixed deposit'])]
                entity_label = "Fixed Deposit"
            else:
                matches = list(all_invs)
                entity_label = "Investment"

            if not matches:
                return nlu, f"📈 You currently have **₹0.00** recorded in **{entity_label}** investments in your database.", False

            tot_val = sum(i.current_value for i in matches)
            tot_cost = sum(i.amount_invested for i in matches)
            items_str = "\n".join([f"• **{i.asset_name}** ({i.asset_type}): Invested ₹{i.amount_invested:,.2f} | Current Value: **₹{i.current_value:,.2f}**" for i in matches])

            return nlu, (
                f"📊 **Your {entity_label} Status (Live Database Records):**\n\n"
                f"{items_str}\n\n"
                f"• **Total Invested in {entity_label}:** ₹{tot_cost:,.2f}\n"
                f"• **Current {entity_label} Portfolio Value:** **₹{tot_val:,.2f}**\n"
                f"• **Total Holding Entries:** {len(matches)}"
            ), False

        # 5B. READ LOANS DATA
        elif nlu.domain == "LOAN":
            active_loans = db.query(Loan).filter(Loan.user_id == current_user.id, Loan.status == "Active").all()
            if active_loans:
                tot_bal = sum(l.remaining_balance for l in active_loans)
                tot_emi = sum(l.emi_amount for l in active_loans)
                items_str = "\n".join([f"• **{l.loan_name}** ({l.loan_type}): Balance ₹{l.remaining_balance:,.2f} | EMI: **₹{l.emi_amount:,.2f}/mo**" for l in active_loans])
                return nlu, (
                    f"🏦 **Your Outstanding Loans (Live Database Records):**\n\n"
                    f"{items_str}\n\n"
                    f"• **Total Remaining Loan Balance:** **₹{tot_bal:,.2f}**\n"
                    f"• **Total Monthly EMI:** **₹{tot_emi:,.2f}**"
                ), False
            else:
                return nlu, "🏦 You currently have **0 active loans** (₹0.00 outstanding) recorded in your database.", False

        # 5C. READ INCOME DATA (Money IN)
        elif nlu.domain == "INCOME":
            incomes = db.query(Income).filter(Income.user_id == current_user.id).all()
            tot_inc = sum(i.amount for i in incomes) or 0.0
            if incomes:
                items_str = "\n".join([f"• **{i.title}** ({i.source}): ₹{i.amount:,.2f}" for i in incomes])
                return nlu, f"💵 **Your Current Income Profile / Money IN (Database Records):**\n\n{items_str}\n\n• **Total Monthly Income:** **₹{tot_inc:,.2f}**", False
            else:
                return nlu, "💵 You currently have **₹0.00** recorded for monthly income in your database.", False

        # 5D. READ EXPENSE DATA (Money OUT)
        elif nlu.domain == "EXPENSE":
            expenses = db.query(Expense).filter(Expense.user_id == current_user.id).all()
            tot_exp = sum(e.amount for e in expenses) or 0.0
            if expenses:
                items_str = "\n".join([f"• **{e.title}** ({e.category}): ₹{e.amount:,.2f}" for e in expenses[-5:]])
                return nlu, f"🛒 **Your Total Monthly Expenses / Money OUT (Database Records):** **₹{tot_exp:,.2f}** across {len(expenses)} expense entries.\n\n**Recent Entries:**\n{items_str}", False
            else:
                return nlu, "🛒 You currently have **₹0.00** recorded in expenses in your database.", False

        # 5E. READ CREDIT CARD DATA
        elif nlu.domain == "CREDIT":
            cards = db.query(CreditCard).filter(CreditCard.user_id == current_user.id).all()
            if cards:
                items_str = "\n".join([f"• **{c.card_name}**: Limit ₹{c.credit_limit:,.2f} | Balance: **₹{c.current_balance:,.2f}**" for c in cards])
                return nlu, f"💳 **Your Credit Card Accounts:**\n\n{items_str}", False
            else:
                return nlu, "💳 No credit card accounts recorded in your database.", False

    # 6. DELETE FINANCIAL DATA INTENT
    if nlu.intent == IntentCategory.DELETE_FINANCIAL_DATA:
        if nlu.domain == "INVESTMENT":
            query = db.query(Investment).filter(Investment.user_id == current_user.id)
            all_invs = query.all()

            if not all_invs:
                return nlu, "📈 No investment records found in your database to delete.", False

            if nlu.entity_type == "MUTUAL_FUND":
                matches = [i for i in all_invs if any(kw in (i.asset_type + " " + i.asset_name).lower() for kw in ['mutual fund', 'mutualfund', 'mf', 'sip'])]
                entity_label = "Mutual Fund"
            elif nlu.entity_type == "STOCKS":
                matches = [i for i in all_invs if any(kw in (i.asset_type + " " + i.asset_name).lower() for kw in ['stock', 'stocks', 'share', 'equity'])]
                entity_label = "Stock"
            elif nlu.entity_type == "ETF":
                matches = [i for i in all_invs if 'etf' in (i.asset_type + " " + i.asset_name).lower()]
                entity_label = "ETF"
            elif nlu.entity_type == "BONDS":
                matches = [i for i in all_invs if any(kw in (i.asset_type + " " + i.asset_name).lower() for kw in ['bond', 'bonds', 'sgb'])]
                entity_label = "Bond"
            elif nlu.entity_type == "FD":
                matches = [i for i in all_invs if any(kw in (i.asset_type + " " + i.asset_name).lower() for kw in ['fd', 'fixed deposit'])]
                entity_label = "Fixed Deposit"
            else:
                matches = list(all_invs)
                entity_label = "Investment"

            if not matches:
                amt_str = f" of ₹{amount:,.2f}" if amount else ""
                return nlu, f"📈 No matching {entity_label} record found in your database{amt_str} to delete.", False

            # Check Partial Amount Reduction (e.g., "remove ₹20,000 from mutual funds")
            if nlu.is_partial and amount and amount > 0:
                holding = sorted(matches, key=lambda x: x.id, reverse=True)[0]
                old_val = holding.current_value
                if holding.current_value > amount:
                    holding.amount_invested = max(0.0, holding.amount_invested - amount)
                    holding.current_value = max(0.0, holding.current_value - amount)
                    db.commit()

                    rem_invs = db.query(Investment).filter(Investment.user_id == current_user.id).all()
                    tot_inv = sum(i.current_value for i in rem_invs)

                    return nlu, (
                        f"Done — I removed ₹{amount:,.2f} from your **{holding.asset_name}** holding. "
                        f"Your remaining {holding.asset_name} investment is **₹{holding.current_value:,.2f}** "
                        f"(Total portfolio value: ₹{tot_inv:,.2f}). The Investment and Dashboard sections have been updated. ✅"
                    ), True
                else:
                    holding_name = holding.asset_name
                    db.delete(holding)
                    db.commit()

                    rem_invs = db.query(Investment).filter(Investment.user_id == current_user.id).all()
                    tot_inv = sum(i.current_value for i in rem_invs)

                    return nlu, (
                        f"Done — I removed the full ₹{old_val:,.2f} from **{holding_name}** and closed the holding. "
                        f"Your updated total portfolio value is **₹{tot_inv:,.2f}**. The Investment and Dashboard sections have been updated. ✅"
                    ), True

            if amount and amount > 0:
                matches_amt = [i for i in matches if i.amount_invested == amount or i.current_value == amount]
                if matches_amt:
                    matches = matches_amt

            if len(matches) == 1 or nlu.reference in ["LAST", "JUST_ADDED"] or "confirm" in msg_lower:
                target_inv = sorted(matches, key=lambda x: x.id, reverse=True)[0]
                inv_name = target_inv.asset_name
                inv_amt = target_inv.amount_invested

                db.delete(target_inv)
                db.commit()

                rem_invs = db.query(Investment).filter(Investment.user_id == current_user.id).all()
                tot_inv = sum(i.current_value for i in rem_invs)

                return nlu, (
                    f"Done — I deleted your **{inv_name}** investment record (₹{inv_amt:,.2f}). "
                    f"Your updated total portfolio value is **₹{tot_inv:,.2f}**. The Investment and Dashboard sections have been updated. ✅"
                ), True
            else:
                items_list = "\n".join([f"{idx+1}. **{i.asset_name}** — ₹{i.amount_invested:,.2f} ({i.asset_type})" for idx, i in enumerate(matches)])
                return nlu, (
                    f"⚠️ **Multiple Matching {entity_label} Records Found:**\n\n{items_list}\n\n"
                    f"Please reply with *\"Delete the one I just added\"* or specify which {entity_label} to remove."
                ), False

        elif nlu.domain == "EXPENSE":
            expenses = db.query(Expense).filter(Expense.user_id == current_user.id).all()
            if not expenses:
                return nlu, "🛒 No expense records found in your database to delete.", False

            matches = list(expenses)
            if amount and amount > 0:
                matches = [e for e in matches if e.amount == amount]

            if not matches:
                amt_str = f" of ₹{amount:,.2f}" if amount else ""
                return nlu, f"🛒 No matching expense record found in your database{amt_str} to delete.", False

            target_exp = sorted(matches, key=lambda x: x.id, reverse=True)[0]
            exp_amt = target_exp.amount
            exp_title = target_exp.title

            db.delete(target_exp)
            db.commit()

            return nlu, (
                f"Done — I deleted the expense record of ₹{exp_amt:,.2f} for **{exp_title}**. "
                f"The Money OUT and Dashboard sections have been updated. ✅"
            ), True

        elif nlu.domain == "INCOME":
            incomes = db.query(Income).filter(Income.user_id == current_user.id).all()
            if not incomes:
                return nlu, "💵 No income records found in your database to delete.", False

            matches = list(incomes)
            if amount and amount > 0:
                matches = [i for i in matches if i.amount == amount]

            if not matches:
                amt_str = f" of ₹{amount:,.2f}" if amount else ""
                return nlu, f"💵 No matching income record found in your database{amt_str} to delete.", False

            target_inc = sorted(matches, key=lambda x: x.id, reverse=True)[0]
            inc_amt = target_inc.amount
            inc_title = target_inc.title

            db.delete(target_inc)
            db.commit()

            return nlu, (
                f"Done — I deleted the income record of ₹{inc_amt:,.2f} ({inc_title}). "
                f"The Money IN and Dashboard sections have been updated. ✅"
            ), True

        elif nlu.domain == "LOAN":
            active_loans = db.query(Loan).filter(Loan.user_id == current_user.id).all()
            if not active_loans:
                return nlu, "🏦 No loan records found in your database to delete.", False

            matches = list(active_loans)
            if amount and amount > 0:
                matches = [l for l in matches if l.total_amount == amount or l.remaining_balance == amount]

            if not matches:
                amt_str = f" of ₹{amount:,.2f}" if amount else ""
                return nlu, f"🏦 No matching loan record found in your database{amt_str} to delete.", False

            target_loan = sorted(matches, key=lambda x: x.id, reverse=True)[0]
            loan_name = target_loan.loan_name
            loan_amt = target_loan.total_amount
            db.delete(target_loan)
            db.commit()

            return nlu, (
                f"Done — I removed the loan account **{loan_name}** (₹{loan_amt:,.2f}). "
                f"The Loans & Credit and Dashboard sections have been updated. ✅"
            ), True

    # 7. CREATE FINANCIAL DATA INTENT
    if nlu.intent == IntentCategory.CREATE_FINANCIAL_DATA:
        rec_amt = amount if (amount and amount > 0) else 0.0

        if nlu.domain == "INVESTMENT":
            asset_type = "Mutual Funds" if nlu.entity_type == "MUTUAL_FUND" else \
                         "Stocks" if nlu.entity_type == "STOCKS" else \
                         "ETFs" if nlu.entity_type == "ETF" else \
                         "Bonds" if nlu.entity_type == "BONDS" else \
                         "FD" if nlu.entity_type == "FD" else "Mutual Funds"

            asset_name = f"{asset_type} Investment"
            new_inv = Investment(
                user_id=current_user.id,
                asset_name=asset_name,
                asset_type=asset_type,
                amount_invested=rec_amt,
                current_value=rec_amt,
                risk_level="Moderate"
            )
            db.add(new_inv)
            db.commit()

            all_inv = db.query(Investment).filter(Investment.user_id == current_user.id).all()
            tot_inv = sum(i.current_value for i in all_inv)

            return nlu, (
                f"Done — I added ₹{rec_amt:,.2f} to your **{asset_type}** holding. "
                f"Your updated total portfolio value is **₹{tot_inv:,.2f}**. The Investment and Dashboard sections have been updated. ✅"
            ), True

        elif nlu.domain == "EXPENSE":
            cat = "Groceries" if nlu.entity_type == "GROCERIES" else ("Food" if nlu.entity_type == "FOOD" else "Miscellaneous")
            title_name = f"{cat} Expense"
            if "grocery" in msg_lower or "groceries" in msg_lower:
                title_name = "Groceries"
            elif "food" in msg_lower:
                title_name = "Food"

            new_exp = Expense(user_id=current_user.id, title=title_name, category=cat, amount=rec_amt, date=datetime.utcnow())
            db.add(new_exp)
            db.commit()

            expenses = db.query(Expense).filter(Expense.user_id == current_user.id).all()
            tot_exp = sum(e.amount for e in expenses)

            return nlu, (
                f"Done — I recorded an expense of ₹{rec_amt:,.2f} for **{title_name}**. "
                f"Your updated monthly expenses total is **₹{tot_exp:,.2f}**. The Money OUT and Dashboard sections have been updated. ✅"
            ), True

        elif nlu.domain == "INCOME":
            inc_title = "Monthly Salary" if "salary" in msg_lower else "Income Stream"
            inc_source = "Salary" if "salary" in msg_lower else "Other"
            
            sal = db.query(Income).filter(Income.user_id == current_user.id, Income.source == inc_source).first()
            if sal:
                if any(w in msg_lower for w in ['add', 'increase', 'extra', 'added']):
                    sal.amount += rec_amt
                else:
                    sal.amount = rec_amt
            else:
                db.add(Income(user_id=current_user.id, title=inc_title, source=inc_source, amount=rec_amt, frequency="Monthly"))
            db.commit()

            incomes = db.query(Income).filter(Income.user_id == current_user.id).all()
            tot_inc = sum(i.amount for i in incomes)

            return nlu, (
                f"Done — I updated your income record to **₹{tot_inc:,.2f}** ({inc_title}). "
                f"The Money IN and Dashboard sections have been updated. ✅"
            ), True

        elif nlu.domain == "LOAN":
            loan_type = "Personal Loan" if "personal" in msg_lower else ("Home Loan" if "home" in msg_lower else "Loan Account")
            rate = 10.5
            tenure = 36
            emi_res = FinancialCalculator.calculate_emi(rec_amt, rate, tenure)
            emi_val = emi_res['emi']

            new_loan = Loan(
                user_id=current_user.id,
                loan_name=f"New {loan_type}",
                loan_type=loan_type,
                total_amount=rec_amt,
                remaining_balance=rec_amt,
                interest_rate=rate,
                emi_amount=emi_val,
                tenure_months=tenure,
                status="Active"
            )
            db.add(new_loan)
            db.commit()

            return nlu, (
                f"Done — I added a new **{loan_type}** account of ₹{rec_amt:,.2f} (Monthly EMI: ₹{emi_val:,.2f}). "
                f"The Loans & Credit and Dashboard sections have been updated. ✅"
            ), True

    # 8. UPDATE FINANCIAL DATA INTENT
    if nlu.intent == IntentCategory.UPDATE_FINANCIAL_DATA:
        rec_amt = amount if (amount and amount > 0) else 0.0

        if nlu.domain == "INVESTMENT":
            invs = db.query(Investment).filter(Investment.user_id == current_user.id).order_by(Investment.id.desc()).all()
            if invs:
                target_inv = invs[0]
                old_amt = target_inv.amount_invested
                target_inv.amount_invested = rec_amt
                target_inv.current_value = rec_amt
                db.commit()

                return nlu, (
                    f"Done — I updated your **{target_inv.asset_name}** investment to **₹{rec_amt:,.2f}**. "
                    f"The Investment and Dashboard sections have been updated. ✅"
                ), True

        elif nlu.domain == "LOAN":
            loans = db.query(Loan).filter(Loan.user_id == current_user.id, Loan.status == "Active").order_by(Loan.id.desc()).all()
            if loans:
                target_loan = loans[0]
                old_amt = target_loan.remaining_balance
                target_loan.remaining_balance = rec_amt
                db.commit()

                return nlu, (
                    f"Done — I updated your **{target_loan.loan_name}** balance to **₹{rec_amt:,.2f}**. "
                    f"The Loans & Credit and Dashboard sections have been updated. ✅"
                ), True

        elif nlu.domain == "CREDIT":
            card = db.query(CreditCard).filter(CreditCard.user_id == current_user.id).first()
            if card:
                old_limit = card.credit_limit
                card.credit_limit = rec_amt
            else:
                card = CreditCard(user_id=current_user.id, card_name="Primary Credit Card", credit_limit=rec_amt, current_balance=0.0)
                db.add(card)
            db.commit()

            return nlu, (
                f"Done — I updated your **{card.card_name}** credit limit to **₹{rec_amt:,.2f}**. "
                f"The Credit and Dashboard sections have been updated. ✅"
            ), True

        elif nlu.domain == "INCOME":
            incomes = db.query(Income).filter(Income.user_id == current_user.id).order_by(Income.id.desc()).all()
            if incomes:
                target_inc = incomes[0]
                target_inc.amount = rec_amt
            else:
                target_inc = Income(user_id=current_user.id, title="Monthly Salary", source="Salary", amount=rec_amt, frequency="Monthly")
                db.add(target_inc)
            db.commit()

            return nlu, (
                f"Done — I updated your salary record to **₹{rec_amt:,.2f}**. "
                f"The Money IN and Dashboard sections have been updated. ✅"
            ), True

    # 9. ADVISORY & GENERAL CONVERSATION INTENTS -> Return None for tool_reply to route to Gemini LLM
    return nlu, "", False


@router.post("/chat", response_model=ChatResponse)
def chat_with_agent(
    req: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Central AI Financial Agent Chat Endpoint.
    Strictly reads and writes live SQLite database records for authenticated current_user.
    """
    try:
        incomes = db.query(Income).filter(Income.user_id == current_user.id).all()
        expenses = db.query(Expense).filter(Expense.user_id == current_user.id).all()
        investments = db.query(Investment).filter(Investment.user_id == current_user.id).all()
        active_loans = db.query(Loan).filter(Loan.user_id == current_user.id, Loan.status == "Active").all()
        cards = db.query(CreditCard).filter(CreditCard.user_id == current_user.id).all()

        tot_inc = sum(i.amount for i in incomes) or 0.0
        tot_exp = sum(e.amount for e in expenses) or 0.0
        tot_debt = sum(l.remaining_balance for l in active_loans) + sum(c.current_balance for c in cards)
        monthly_emi = sum(l.emi_amount for l in active_loans)
        
        cs_data = get_current_credit_score(current_user, db)
        c_score = cs_data["score"]

        user_context = {
            "user_name": current_user.full_name or current_user.email,
            "monthly_income": tot_inc,
            "monthly_expenses": tot_exp,
            "net_savings": max(0.0, tot_inc - tot_exp),
            "total_debt": tot_debt,
            "monthly_emi": monthly_emi,
            "credit_score": c_score,
            "investments_summary": [{"asset": i.asset_name, "value": i.current_value} for i in investments],
            "active_loans": [{"loan": l.loan_name, "balance": l.remaining_balance, "emi": l.emi_amount} for l in active_loans]
        }

        history_records = db.query(ChatHistory).filter(
            ChatHistory.user_id == current_user.id,
            ChatHistory.session_id == req.session_id
        ).order_by(ChatHistory.timestamp.asc()).all()

        history = [{"sender": h.sender, "message": h.message} for h in history_records[-6:]]

        # 1. Process Command via Action & NLU Engine
        nlu, tool_reply, action_done = process_ai_agent_command(req.message, current_user, db, user_context, history)

        if tool_reply:
            ai_reply = tool_reply
        else:
            # Fallback to LLM / Gemini Service with real DB context & NLU details
            ai_reply = gemini_service.chat_assistant(req.message, user_context, history, nlu.__dict__ if nlu else None)

        # Record User Chat in DB
        db.add(ChatHistory(
            user_id=current_user.id,
            session_id=req.session_id,
            sender="user",
            message=req.message,
            context_used_json=user_context
        ))

        # Record AI Chat in DB
        db.add(ChatHistory(
            user_id=current_user.id,
            session_id=req.session_id,
            sender="ai",
            message=ai_reply,
            context_used_json=user_context
        ))
        db.commit()

        return ChatResponse(
            sender="ai",
            message=ai_reply,
            action_executed=action_done,
            timestamp=datetime.utcnow()
        )

    except Exception as e:
        error_logger.error(f"Error in AI Financial Agent: {str(e)}")
        db.rollback()
        return ChatResponse(
            sender="ai",
            message=f"I couldn't process your financial request because a database operation error occurred. Your existing records have not been changed. Details: {str(e)}",
            action_executed=False,
            timestamp=datetime.utcnow()
        )

@router.get("/chat/history")
def get_chat_history(
    session_id: str = "default",
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    return db.query(ChatHistory).filter(
        ChatHistory.user_id == current_user.id,
        ChatHistory.session_id == session_id
    ).order_by(ChatHistory.timestamp.asc()).all()

@router.get("/sessions")
def get_chat_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chats = db.query(ChatHistory).filter(
        ChatHistory.user_id == current_user.id
    ).order_by(ChatHistory.timestamp.asc()).all()

    sessions_map = {}
    for c in chats:
        sid = c.session_id or "default"
        clean_msg = (c.message or "").strip().replace("\n", " ")
        is_user = c.sender == "user"

        if sid not in sessions_map:
            title = (clean_msg[:35] + "...") if len(clean_msg) > 35 else clean_msg if (is_user and clean_msg) else "Financial Conversation"
            sessions_map[sid] = {
                "session_id": sid,
                "title": title if title else "Financial Conversation",
                "has_user_title": is_user and bool(clean_msg),
                "last_updated": c.timestamp,
                "message_count": 1
            }
        else:
            sessions_map[sid]["message_count"] += 1
            sessions_map[sid]["last_updated"] = c.timestamp
            if is_user and clean_msg and not sessions_map[sid]["has_user_title"]:
                sessions_map[sid]["title"] = (clean_msg[:35] + "...") if len(clean_msg) > 35 else clean_msg
                sessions_map[sid]["has_user_title"] = True

    session_list = list(sessions_map.values())
    session_list.sort(key=lambda s: s["last_updated"], reverse=True)
    return session_list

@router.delete("/session/{session_id}")
def delete_chat_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    db.query(ChatHistory).filter(
        ChatHistory.user_id == current_user.id,
        ChatHistory.session_id == session_id
    ).delete()
    db.commit()
    return {"message": f"Session {session_id} deleted successfully"}

@router.delete("/clear-all-sessions")
def clear_all_chat_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    db.query(ChatHistory).filter(ChatHistory.user_id == current_user.id).delete()
    db.commit()
    return {"message": "All chat history cleared successfully"}
