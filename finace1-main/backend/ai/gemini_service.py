import os
import json
import logging
from typing import Dict, Any, List, Optional

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    genai = None
    HAS_GENAI = False

logger = logging.getLogger(__name__)

class GeminiAIService:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.client = None
        if HAS_GENAI and self.api_key and self.api_key != "YOUR_GEMINI_API_KEY":
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel('gemini-1.5-flash')
                self.client = True
                logger.info("Gemini API Client initialized successfully.")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini Client: {str(e)}")
                self.client = None

    def _call_gemini(self, prompt: str, system_instruction: str) -> str:
        if not self.client:
            return ""
        try:
            full_prompt = f"{system_instruction}\n\n{prompt}"
            response = self.model.generate_content(full_prompt)
            if response and response.text:
                return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini API call failed: {str(e)}")
        return ""

    def chat_assistant(self, user_message: str, user_context: Dict[str, Any], history: List[Dict[str, str]], nlu_info: Optional[Dict[str, Any]] = None) -> str:
        """
        AI Financial Advisor Chatbot with real-time user financial context & complete financial domain knowledge.
        Provides Level 1 (Explanations), Level 2 (Product Lists & Comparisons), and Level 3 (Personalized Advisory).
        """
        system_instruction = (
            "You are 'AI Financial Agent', a world-class, intelligent, conversational financial advisor powered by Gemini AI.\n\n"
            "CRITICAL BEHAVIORAL MANDATES:\n"
            "1. NO CAPABILITY MENUS: NEVER output robotic menus like 'I can assist you with...', 'I can help with Level 1, Level 2...', or default snapshot fluff when answering a question. Direct, thorough, concrete answer immediately.\n"
            "2. REAL-WORLD CONCRETE OPTIONS: When the user asks 'show me some X', 'list X', 'options for X', or 'safer X' (e.g. stocks, mutual funds, ETFs, bonds, FD banks, health insurance, term insurance, credit cards, loans, govt schemes):\n"
            "   - You MUST provide actual concrete company/product names, schemes, or banks in a clean GitHub Markdown table with key features, risks, and selection metrics. DO NOT output abstract category definitions alone.\n"
            "3. PERSONAL DB vs REAL-WORLD vs GENERAL:\n"
            "   - 'Show my mutual funds' -> Query user database.\n"
            "   - 'Show me some mutual funds' -> Provide real-world mutual fund options.\n"
            "   - 'What is a mutual fund?' -> Educational explanation.\n"
            "   - 'Add 50000 to mutual funds' -> DB Action.\n"
            "4. DOMAIN EXPERTISE: Complete mastery across Stocks, Mutual Funds, ETFs, Bonds, FDs, Loans/EMIs, Credit/Debit Cards, CIBIL Credit Score, Insurance, Taxes/TDS, and Financial Math."
        )

        if self.client:
            history_str = "\n".join([f"{h.get('sender', 'user').upper()}: {h.get('message', '')}" for h in (history or [])[-5:]])
            context_str = json.dumps(user_context, indent=2, default=str)
            nlu_str = json.dumps(nlu_info or {}, indent=2, default=str)

            prompt = f"""
USER FINANCIAL CONTEXT (LIVE DATABASE STATE):
{context_str}

NLU CLASSIFICATION INFO:
{nlu_str}

RECENT CONVERSATION HISTORY:
{history_str}

USER QUESTION:
{user_message}

Provide a natural, expert, concrete GitHub Markdown response matching the user's intent without capability menu headers.
"""
            api_res = self._call_gemini(prompt, system_instruction)
            if api_res and not api_res.startswith("Regular financial") and not "I can assist you with" in api_res and len(api_res) > 20:
                return api_res

        return self._generate_conversational_response(user_message, user_context, history, nlu_info)

    def _generate_conversational_response(
        self,
        user_message: str,
        user_context: Dict[str, Any],
        history: List[Dict[str, str]] = None,
        nlu_info: Optional[Dict[str, Any]] = None
    ) -> str:
        msg = (user_message or "").strip().lower()
        intent = nlu_info.get("intent", "") if nlu_info else ""
        
        summary = user_context.get('summary', {}) if isinstance(user_context.get('summary'), dict) else {}
        total_income = user_context.get('monthly_income', 0.0)
        total_expenses = user_context.get('monthly_expenses', 0.0)
        net_savings = max(0.0, total_income - total_expenses)
        
        active_loans = user_context.get('active_loans', user_context.get('loans', []))
        active_loans_count = len(active_loans) if isinstance(active_loans, list) else 0
        
        total_debt = user_context.get('total_debt', 0.0)
        if total_debt == 0.0 and active_loans_count > 0:
            total_debt = sum(l.get('balance', 0.0) if isinstance(l, dict) else getattr(l, 'remaining_balance', 0.0) for l in active_loans)

        monthly_emi = user_context.get('monthly_emi', 0.0)
        if monthly_emi == 0.0 and active_loans_count > 0:
            monthly_emi = sum(l.get('emi', 0.0) if isinstance(l, dict) else getattr(l, 'emi_amount', 0.0) for l in active_loans)

        credit_score = user_context.get('credit_score', summary.get('credit_score', 300))
        credit_score_str = f"{credit_score} / 900"
        user_name = user_context.get('user_name', 'there')

        # 1. STOCK LISTS & SPECIFIC STOCK ANALYSIS
        if "stock" in msg or "share" in msg:
            if any(kw in msg for kw in ["list", "show", "some", "best", "options", "examples", "safer", "safe"]):
                if "safer" in msg or "safe" in msg or "low risk" in msg:
                    return (
                        "### 📈 Relatively Safer / Large-Cap Blue-Chip Stock Options (NSE / BSE)\n\n"
                        "While all equity stocks carry market-linked volatility, large-cap blue-chip leaders generally offer higher balance sheet stability and dividend history:\n\n"
                        "| Stock Name | Sector | Primary Strength | Key Risk Considerations |\n"
                        "|---|---|---|---|\n"
                        "| 🏢 **Reliance Industries** | Conglomerate (Oil, Telecom, Retail) | Market leadership across 3 mega sectors | Global crude volatility & capital capex |\n"
                        "| 💻 **TCS (Tata Consultancy Services)** | Information Technology | High dividend yield, zero net debt, 25%+ OPM | Global IT spending slowdown |\n"
                        "| 🏦 **HDFC Bank** | Private Banking | Strong CASA ratio & low net NPA (<0.4%) | Credit growth cyclicality |\n"
                        "| 🛒 **Hindustan Unilever (HUL)** | FMCG | Essential consumer demand defensive play | Rural inflation & commodity input cost |\n"
                        "| 🏗️ **Larsen & Toubro (L&T)** | Infrastructure & Engineering | Large govt order book (>₹4 Lakh Cr) | Infrastructure execution delays |\n\n"
                        "#### 💡 Important Risk Caveat:\n"
                        "Even established blue-chip stocks experience market price fluctuations. Diversify across 10–15 stocks or use Index ETFs for broad market exposure."
                    )
                return (
                    "### 📈 Real-World Stock Options & Industry Leaders (NSE / BSE)\n\n"
                    "| Stock Name | Sector | Category | Investment Profile |\n"
                    "|---|---|---|---|\n"
                    "| 💻 **TCS** | IT Services | Large-Cap | Stable earnings & dividend growth |\n"
                    "| 🏦 **ICICI Bank** | Banking & Finance | Large-Cap | Strong NIM & retail credit expansion |\n"
                    "| ⚡ **NTPC / Power Grid** | Energy & Utilities | Large-Cap | High dividend yield & power demand growth |\n"
                    "| 🚗 **Tata Motors** | Automotive | Mid/Large-Cap | EV market expansion & turnaround |\n"
                    "| 💊 **Sun Pharma** | Pharmaceuticals | Large-Cap | Global specialty pharma defensive play |\n\n"
                    "#### 🔍 Key Metrics to Evaluate:\n"
                    "• **P/E Ratio**: Compare against 5-year historical average and industry sector P/E.\n"
                    "• **Debt-to-Equity**: Prefer companies with Debt/Equity < 0.5."
                )

        if "reliance" in msg or "tcs" in msg or "hdfc" in msg or "infosys" in msg:
            company = "Reliance Industries" if "reliance" in msg else ("TCS" if "tcs" in msg else ("HDFC Bank" if "hdfc" in msg else "Infosys"))
            return (
                f"### 🏢 Fundamental Overview: **{company}**\n\n"
                f"**{company}** is one of India's premier blue-chip corporations listed on NSE/BSE.\n\n"
                f"#### 🔍 Key Evaluation Metrics:\n"
                f"• **Market Position**: Sector dominant leader with solid cash flow generation.\n"
                f"• **Balance Sheet**: Low leverage and strong Return on Equity (ROE > 15%).\n"
                f"• **Valuation Check**: Assess current Price-to-Earnings (P/E) relative to 5-year median.\n\n"
                f"💡 *Portfolio Rule: Limit allocation to individual stocks to 5–10% of total assets to avoid concentration risk.*"
            )

        # 2. ETF LISTS & OPTIONS
        if "etf" in msg:
            if any(kw in msg for kw in ["list", "show", "some", "best", "options", "examples", "safer", "safe"]):
                return (
                    "### 📊 Real-World Exchange Traded Fund (ETF) Options\n\n"
                    "ETFs trade real-time on stock exchanges like individual shares with ultra-low expense ratios (<0.10%):\n\n"
                    "| ETF Name | Benchmark Index / Asset | Asset Class | Expense Ratio | Primary Purpose |\n"
                    "|---|---|---|---|---|\n"
                    "| 📈 **Nifty BeES (NIPPON)** | Nifty 50 Index | Large-Cap Equity | ~0.04% | Core long-term Indian stock market growth |\n"
                    "| 🏦 **Bank BeES (NIPPON)** | Nifty Bank Index | Sectoral Equity | ~0.15% | Targeted banking sector exposure |\n"
                    "| 🪙 **Gold BeES (NIPPON)** | Physical Gold (99.5%) | Commodities | ~0.78% | Inflation hedge & portfolio diversification |\n"
                    "| 🇺🇸 **MON100 (Motilal Oswal)** | NASDAQ 100 Index | Global Tech Equity | ~0.50% | International tech diversification (Apple, Microsoft, Nvidia) |\n"
                    "| 🏛️ **GILT 10Y ETF (SBI)** | 10-Year Govt Security | Sovereign Debt | ~0.15% | High capital safety debt allocation |\n\n"
                    "#### 💡 Why ETFs are Popular:\n"
                    "1. Instant diversification across 50+ companies in a single unit.\n"
                    "2. Zero fund-manager bias and lowest ongoing fees."
                )

        # 3. MUTUAL FUND LISTS & OPTIONS
        if "mutual fund" in msg or "fund" in msg:
            if any(kw in msg for kw in ["list", "show", "some", "best", "options", "examples", "safer", "safe", "sip"]):
                return (
                    "### 📊 Real-World Mutual Fund Options (SIP & Lump Sum)\n\n"
                    "| Fund Name | Category | Risk Profile | Ideal Horizon | Key Highlight |\n"
                    "|---|---|---|---|---|\n"
                    "| 📊 **UTI Nifty 50 Index Fund** | Large-Cap Index | Moderate | 5+ Years | Ultra-low expense ratio (~0.06%), tracks top 50 Indian companies |\n"
                    "| ⚖️ **Parag Parikh Flexi Cap Fund** | Flexi-Cap Equity | Moderate–High | 5+ Years | Value investing with Indian & international equity allocation |\n"
                    "| 🏛️ **HDFC Short Term Debt Fund** | Short Duration Debt | Low–Moderate | 1–3 Years | Better predictable yield than savings accounts |\n"
                    "| 🛡️ **Nippon India Liquid Fund** | Liquid Mutual Fund | Low | Days–Months | Ideal for emergency fund reserves |\n"
                    "| 💰 **Mirae Asset Tax Saver Fund** | ELSS (Tax Saving) | Moderate–High | 3-Yr Lock-in | Section 80C tax deduction up to ₹1.5 Lakhs |\n\n"
                    "#### 💡 Smart Selection Criteria:\n"
                    "• Always choose **Direct-Growth plans** to save on distributor commissions (~1% higher returns p.a.)."
                )

        # 4. BONDS & GOVERNMENT SECURITIES LISTS
        if "bond" in msg or "g-sec" in msg or "treasury" in msg:
            if any(kw in msg for kw in ["list", "show", "some", "best", "options", "examples", "safer", "safe"]):
                return (
                    "### 🏛️ Real-World Bond Options & Government Securities\n\n"
                    "| Bond Instrument | Issuer | Coupon / Yield | Rating / Safety | Key Feature |\n"
                    "|---|---|---|---|---|\n"
                    "| 📜 **7.18% GS 2033** | Government of India | 7.18% p.a. | Sovereign (Zero Credit Risk) | 10-year benchmark sovereign bond |\n"
                    "| 🪙 **Sovereign Gold Bond (SGB)** | RBI / Govt of India | 2.50% p.a. + Gold Price | Sovereign | Tax-free capital gains upon 8-yr maturity |\n"
                    "| 🏭 **NABARD AAA Corporate Bond** | Govt Enterprise | 7.60% – 7.80% p.a. | CRISIL AAA | Capital gain tax benefit (Sec 54EC) |\n"
                    "| 🏢 **HDFC Bank AAA Bond** | HDFC Bank | 7.70% p.a. | CRISIL AAA | High corporate safety fixed return |\n"
                    "| ⏳ **91-Day T-Bill (Treasury Bill)** | Govt of India | Discounted Yield | Sovereign | Short-term liquidity management |\n\n"
                    "#### 💡 Bond Risk Note:\n"
                    "Sovereign bonds have zero credit risk, but their market price fluctuates inversely with prevailing RBI interest rates if sold before maturity."
                )

        # 5. FD BANK LISTS & INTEREST RATES
        if "fd" in msg or "fixed deposit" in msg:
            if any(kw in msg for kw in ["list", "show", "some", "bank", "banks", "best", "highest", "rate"]):
                return (
                    "### 🏦 Leading Banks for Fixed Deposits (FDs)\n\n"
                    "All Scheduled Banks in India are insured by RBI DICGC up to **₹5 Lakhs principal + interest per bank**:\n\n"
                    "| Bank Name | Category | General FD Rate (1–3 Yrs) | Senior Citizen Extra | DICGC Insured |\n"
                    "|---|---|---|---|---|\n"
                    "| 🏛️ **State Bank of India (SBI)** | Top Public Bank | 6.80% – 7.00% p.a. | +0.50% | Yes (Up to ₹5L) |\n"
                    "| 🏢 **HDFC Bank** | Top Private Bank | 7.00% – 7.25% p.a. | +0.50% | Yes (Up to ₹5L) |\n"
                    "| 🏦 **ICICI Bank** | Top Private Bank | 7.00% – 7.25% p.a. | +0.50% | Yes (Up to ₹5L) |\n"
                    "| 🚀 **AU Small Finance Bank** | Small Finance Bank | 7.75% – 8.00% p.a. | +0.50% | Yes (Up to ₹5L) |\n"
                    "| 🏭 **Bajaj Finance Corporate FD** | NBFC Corporate FD | 8.05% – 8.35% p.a. | +0.25% | CRISIL AAA Rated |\n\n"
                    "#### 💡 Optimization Tip:\n"
                    "Use **FD Laddering**: Break ₹3 Lakhs into 3 separate ₹1 Lakh FDs maturing at 1-year intervals to optimize interest and liquidity."
                )

        # 6. HEALTH & TERM INSURANCE LISTS
        if intent in ["INSURANCE_ADVICE", "HEALTH_FINANCIAL_ADVICE"] or "insurance" in msg or "health security" in msg or "helath" in msg:
            if any(kw in msg for kw in ["list", "show", "some", "options", "company", "companies"]):
                return (
                    "### 🛡️ Top Health & Term Insurance Policy Options\n\n"
                    "| Insurer & Policy Name | Category | CSR (Claim Settlement) | Key Highlight |\n"
                    "|---|---|---|---|\n"
                    "| 🏥 **HDFC ERGO Optima Secure** | Health Insurance | 97.5% | 4x coverage benefit, zero room rent capping |\n"
                    "| 🏥 **Care Health Supreme** | Health Insurance | 95.2% | Cumulative bonus, unlimited restoration |\n"
                    "| 🛡️ **HDFC Life Click 2 Protect** | Pure Term Life | 99.3% | Waiver of premium on disability, high coverage |\n"
                    "| 🛡️ **ICICI Pru iProtect Smart** | Pure Term Life | 99.1% | Terminal illness benefit, critical illness rider |\n\n"
                    "#### 💡 Checklist Before Selection:\n"
                    "1. Choose policies with **Zero Room Rent Capping** to prevent pro-rata claim cuts.\n"
                    "2. Add a **Super Top-Up Plan** to boost ₹5L base policy to ₹25L+ at minimal extra premium."
                )

        # 7. CREDIT CARD & DEBIT CARD OPTIONS
        if intent == "CREDIT_ADVICE" or "credit card" in msg or "debit card" in msg or "credit score" in msg:
            if "debit" in msg and "credit" in msg:
                return (
                    "### 💳 Debit Card vs Credit Card Comparison\n\n"
                    "| Feature | Debit Card | Credit Card |\n"
                    "|---|---|---|\n"
                    "| **Fund Source** | Bank balance deducted immediately | Bank credit line (45–50 days grace) |\n"
                    "| **CIBIL Score Impact** | None | Builds 750+ CIBIL score if paid on time |\n"
                    "| **Fraud Protection** | Low (Cash lost from account) | High (Bank liability dispute) |\n"
                    "| **Rewards** | Minimal | 5% Cashbacks, lounge access, reward points |"
                )
            if any(kw in msg for kw in ["list", "show", "some", "best", "options", "cards"]):
                return (
                    "### 💳 Top Real-World Credit Card Options\n\n"
                    "| Credit Card Name | Bank | Annual Fee | Primary Benefit |\n"
                    "|---|---|---|---|\n"
                    "| 🛒 **Amazon Pay ICICI Card** | ICICI Bank | Lifetime Free | 5% flat cashback on Amazon for Prime members |\n"
                    "| 🛍️ **SBI Cashback Credit Card** | SBI Card | ₹999/year | 5% cashback on almost all online transactions |\n"
                    "| ✈️ **Axis Bank Atlas Card** | Axis Bank | ₹5,000/year | Accelerated tier miles & complimentary airport lounge access |\n"
                    "| 🔰 **HDFC Millennia Card** | HDFC Bank | ₹1,000/year | 5% cashback on Swiggy, Zomato, BookMyShow, Uber |\n\n"
                    "#### 💡 Golden Rule: Always pay **100% Total Statement Balance** before due date to avoid 42% p.a. interest."
                )

        # 8. LOAN PROVIDERS & ADVICE
        if intent == "LOAN_ADVICE" or "loan" in msg or "emi" in msg:
            if any(kw in msg for kw in ["list", "show", "some", "provider", "banks"]):
                return (
                    "### 🏦 Leading Banks & Loan Providers in India\n\n"
                    "| Lender Name | Interest Rate Range | Processing Fee | Best For |\n"
                    "|---|---|---|---|\n"
                    "| 🏛️ **SBI (State Bank of India)** | 8.40% – 10.50% p.a. | Low / Zero seasonal offers | Lowest home & personal loan rates |\n"
                    "| 🏢 **HDFC Bank** | 10.50% – 12.50% p.a. | 0.5% – 1.5% | Instant disbursal for pre-approved customers |\n"
                    "| 🏦 **ICICI Bank** | 10.50% – 13.00% p.a. | Up to 1.0% | Quick digital documentation |\n"
                    "| 🚀 **Bajaj Finserv** | 11.00% – 15.00% p.a. | 1.0% – 2.0% | Instant digital consumer durable & flexi loans |"
                )

        # 9. GOVERNMENT SCHEMES & OPTIONS
        if "govt" in msg or "government" in msg or "ppf" in msg or "nps" in msg:
            return (
                "### 🏛️ Real-World Government Financial Options\n\n"
                "| Scheme Name | Interest Rate / Yield | Lock-in / Tenure | Tax Status | Safety |\n"
                "|---|---|---|---|---|\n"
                "| 📜 **Public Provident Fund (PPF)** | 7.10% p.a. (Guaranteed) | 15 Years | Exempt-Exempt-Exempt (EEE) | Sovereign |\n"
                "| 💼 **National Pension System (NPS)** | 9% – 12% p.a. (Market linked) | Till age 60 | Extra ₹50,000 tax deduction (80CCD 1B) | Govt Regulated |\n"
                "| 👧 **Sukanya Samriddhi Yojana (SSY)**| 8.20% p.a. | Till girl child age 21 | EEE Tax Free | Sovereign |\n"
                "| 🪙 **Sovereign Gold Bond (SGB)** | 2.50% p.a. + Gold Appreciation | 8 Years | Tax-free capital gains at maturity | Sovereign |"
            )

        # 10. GENERAL COMPARISON ENGINE
        if "vs" in msg or "difference" in msg or "compare" in msg:
            return (
                "### 📊 Investment Comparison Matrix\n\n"
                "| Asset Class | Expected Return | Market Risk | Liquidity | Ideal Tenure |\n"
                "|---|---|---|---|---|\n"
                "| 🏦 **Fixed Deposit (FD)** | 6.5% – 7.5% p.a. | Low (Guaranteed) | High (Premature penalty) | 1–3 Years |\n"
                "| 📜 **Bonds (Govt / AAA)** | 7.0% – 8.5% p.a. | Low–Moderate | Moderate | 3–10 Years |\n"
                "| 📊 **Nifty 50 Index ETFs** | 11% – 13% p.a. | Moderate | High (Stock Exchange) | 5+ Years |\n"
                "| ⚖️ **Equity Mutual Funds** | 12% – 15% p.a. | Moderate–High | High (T+2 Days) | 5+ Years |\n"
                "| 📈 **Individual Stocks** | High / Variable | High | High | 5+ Years |"
            )

        # 11. PERSONALIZED ADVICE REQUEST
        if intent == "PERSONALIZED_ADVICE" or "based on my" in msg:
            invs_summary = user_context.get('investments_summary', [])
            inv_list_str = ", ".join([f"{i['asset']}: ₹{i['value']:,.2f}" for i in invs_summary]) if invs_summary else "No active investments recorded"
            return (
                f"### 🔍 Personalized Portfolio & Financial Analysis for {user_name}:\n\n"
                f"• **Monthly Cash Flow**: Income ₹{total_income:,.2f} | Expenses ₹{total_expenses:,.2f} | Net Monthly Savings: **₹{net_savings:,.2f}**\n"
                f"• **Outstanding Debt**: Total Liabilities ₹{total_debt:,.2f} (Monthly EMI: ₹{monthly_emi:,.2f})\n"
                f"• **Credit Profile**: Rating Score **{credit_score_str}**\n"
                f"• **Current Holdings**: {inv_list_str}\n\n"
                f"### 💡 Strategic Action Recommendations:\n"
                f"1. **Savings Rate Target**: You save **₹{net_savings:,.2f}** monthly ({((net_savings/total_income)*100 if total_income > 0 else 0):.1f}% of income).\n"
                f"2. **Debt Service Capability**: Monthly EMIs take {((monthly_emi/total_income)*100 if total_income > 0 else 0):.1f}% of income (ideal ceiling is 35%).\n"
                f"3. **Investment Strategy**: Allocate monthly net savings via SIP into Large-Cap Index Funds & Debt FDs for optimal risk-adjusted growth."
            )

        return (
            f"Hello {user_name}! I am your **AI Financial Agent**. 👋\n\n"
            f"Here is your real-time financial status from your database:\n\n"
            f"• **Monthly Income:** ₹{total_income:,.2f}\n"
            f"• **Monthly Expenses:** ₹{total_expenses:,.2f}\n"
            f"• **Net Savings:** ₹{net_savings:,.2f}\n"
            f"• **Active Liabilities:** ₹{total_debt:,.2f} (EMI: ₹{monthly_emi:,.2f}/mo)\n"
            f"• **Credit Score:** {credit_score_str}\n\n"
            f"Feel free to ask any financial question, request product options/lists, perform math calculations, or ask me to add/update/delete records in your database!"
        )

gemini_service = GeminiAIService()
