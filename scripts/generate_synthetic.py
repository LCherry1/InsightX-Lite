"""
Generate a synthetic student-loan applications dataset with benign + fraudulent patterns.
Writes data/raw/applications.csv
"""
import os, random, uuid
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

BASE = os.path.dirname(os.path.dirname(__file__))
RAW = os.path.join(BASE, "data", "raw")
os.makedirs(RAW, exist_ok=True)

N = 5000  # number of applications

np.random.seed(42)
random.seed(42)

def random_email(name):
    domains = ["gmail.com","yahoo.com","outlook.com","proton.me","tempmail.dev","mailinator.com"]
    return f"{name.lower().replace(' ','')}{np.random.randint(10,9999)}@{np.random.choice(domains)}"

def random_phone():
    return f"+27{np.random.randint(600000000, 899999999)}"

def random_addr():
    streets = ["Oak St", "Maple Ave", "Pine Rd", "Birch Ln", "Cedar Blvd", "Willow Way"]
    return f"{np.random.randint(1, 999)} {np.random.choice(streets)}, City {np.random.randint(1,50)}"

def random_employer():
    pool = ["Checkers", "PicknPay", "Nandoos", "TechnoSoft", "EduHub", "MegaMart", "Kool Kola", "X-Services LLC"]
    # include some suspicious variants
    if np.random.rand() < 0.05:
        return random.choice(["Incognito Ltd", "Cash-Only", "N/A", "Temp Work", "Unknown"])
    return random.choice(pool)

def random_purpose():
    return np.random.choice(["Tuition","Accommodation","Books","Equipment","Transport"], p=[0.5,0.2,0.15,0.1,0.05])

def synth():
    rows = []
    start = datetime(2024,1,1)
    for i in range(N):
        application_id = str(uuid.uuid4())[:8]
        name = random.choice(["Alex Smith","Sam Jones","Jordan Lee","Aisha Khan","Lebo Dlamini","Thabo Mokoena","Emily Brown","Chris Kim","Sara Ahmed","Diego Lopez"])
        dob = datetime(1999,1,1) + timedelta(days=int(np.random.randint(0, 365*15)))
        id_number = f"{np.random.randint(750101, 990101)}{np.random.randint(1000000, 9999999)}"
        email = random_email(name)
        phone = random_phone()
        address = random_addr()
        ip = f"192.168.{np.random.randint(0,255)}.{np.random.randint(1,255)}"
        device_id = f"dev-{np.random.randint(1000,9999)}"
        bank_account = f"ACC{np.random.randint(10000000,99999999)}"
        employer = random_employer()
        income = np.random.randint(3000, 25000)
        expenses = int(income * np.random.uniform(0.3, 0.9))
        requested_amount = np.random.randint(5000, 120000)
        study_institution = random.choice(["UCT","Wits","UP","UJ","Stellenbosch","UKZN","NWU","CUT"])
        application_date = start + timedelta(days=int(np.random.randint(0, 400)))
        prior_defaults = np.random.binomial(1, 0.08)
        credit_score = np.clip(int(np.random.normal(580, 90)), 300, 850)
        purpose = random_purpose()

        # baseline label (rare fraud ~6%)
        is_fraud = np.random.binomial(1, 0.06)

        rows.append({
            "application_id": application_id,
            "applicant_id": f"app-{np.random.randint(1000,9999)}",
            "name": name,
            "dob": dob.date().isoformat(),
            "id_number": id_number,
            "email": email,
            "phone": phone,
            "address": address,
            "ip": ip,
            "device_id": device_id,
            "bank_account": bank_account,
            "employer": employer,
            "income": income,
            "expenses": expenses,
            "requested_amount": requested_amount,
            "purpose": purpose,
            "study_institution": study_institution,
            "application_date": application_date.date().isoformat(),
            "prior_defaults": prior_defaults,
            "credit_score": credit_score,
            "is_fraud": is_fraud
        })

    df = pd.DataFrame(rows)

    # Inject fraud patterns: device/bank reuse rings, income vs request anomalies, temp emails
    # 1) device rings
    ring_devices = [f"dev-{k}" for k in np.random.choice(range(1000,9999), 25, replace=False)]
    df.loc[df.sample(frac=0.04, random_state=7).index, "device_id"] = np.random.choice(ring_devices, size=int(0.04*N))
    # 2) bank account reuse
    reuse_accounts = [f"ACC{z}" for z in np.random.choice(range(10000000,99999999), 30, replace=False)]
    df.loc[df.sample(frac=0.035, random_state=9).index, "bank_account"] = np.random.choice(reuse_accounts, size=int(0.035*N))
    # 3) high request / low income
    idx = df.sample(frac=0.05, random_state=12).index
    df.loc[idx, "income"] = df.loc[idx, "income"] * 0.4
    df.loc[idx, "requested_amount"] = df.loc[idx, "requested_amount"] * 1.6
    # 4) temp domains more likely fraud
    temp_idx = df["email"].str.contains("tempmail|mailinator", case=False, regex=True)
    df.loc[temp_idx, "is_fraud"] = np.where(np.random.rand(temp_idx.sum()) > 0.5, 1, df.loc[temp_idx, "is_fraud"])

    out = os.path.join(RAW, "applications.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {out} with {len(df):,} rows")

if __name__ == "__main__":
    synth()
