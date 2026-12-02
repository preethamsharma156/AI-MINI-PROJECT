import streamlit as st
import pandas as pd
import numpy as np
import random
import string

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Password Strength Analyzer",
    page_icon="🛡️",
    layout="centered"
)


# ==========================================
# 2. ORIGINAL TRAINING DATASET
# ==========================================

weak_passwords = [
    '123456', 'password', 'admin', 'qwerty',
    'welcome1', 'letmein', 'iloveyou', 'football',
    'monkey', '111111', 'sunshine', 'princess'
]

medium_passwords = [
    'Summer2024!', 'Tiger_99', 'BlueSky#1',
    'CoffeeBreak8', 'Seattle99!', 'Student2025@',
    'Developer#1', 'Password_OK', 'July1995!',
    'AustinTX1'
]

strong_passwords = [
    'k#9P_mZ8$qL', 'vB7*xW!2pQ', '9$mXp!Lq#8',
    'wP!20_zM@1', '8*Lz#Qp&v9', 'mK9!v2&Xp_W',
    'pQ#8!vR9$mX', 'Z9*zP@3q_9x',
    '7$vB!8pKzW#', 'T8*wP!20zM',
    'xhPEhv2008@%fbr'
]


# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================

def extract_features(password):

    return [
        len(password),
        sum(c.isupper() for c in password),
        sum(c.islower() for c in password),
        sum(c.isdigit() for c in password),
        sum(not c.isalnum() for c in password),
        len(set(password)) / max(len(password), 1)
    ]


# ==========================================
# 4. TRAIN AI MODEL
# ==========================================

@st.cache_resource
def train_model():

    rng = random.Random(42)

    passwords = (
        weak_passwords.copy()
        + medium_passwords.copy()
        + strong_passwords.copy()
    )

    labels = (
        [0] * len(weak_passwords)
        + [1] * len(medium_passwords)
        + [2] * len(strong_passwords)
    )

    # Generate additional weak examples

    weak_words = [
        'password', 'admin', 'qwerty',
        'monkey', 'welcome', 'football',
        'sunshine', 'princess', 'dragon',
        'hello', 'letmein', 'iloveyou'
    ]

    for _ in range(400):

        word = rng.choice(weak_words)

        variation = rng.choice([
            word,
            word + str(rng.randint(1, 999)),
            word + word,
            str(rng.randint(100000, 999999))
        ])

        passwords.append(variation)
        labels.append(0)

    # Generate additional medium examples

    medium_words = [
        'Summer', 'Tiger', 'BlueSky',
        'CoffeeBreak', 'Seattle', 'Student',
        'Developer', 'Password', 'July', 'Austin'
    ]

    for _ in range(400):

        word = rng.choice(medium_words)

        variation = rng.choice([
            word + str(rng.randint(2020, 2029)),
            word + '@' + str(rng.randint(10, 99)),
            word + '#' + str(rng.randint(1, 999)),
            word + str(rng.randint(10, 99)) + '!'
        ])

        passwords.append(variation)
        labels.append(1)

    # Generate additional strong examples

    characters = (
        string.ascii_letters
        + string.digits
        + "!@#$%^&*_-"
    )

    for _ in range(400):

        length = rng.randint(12, 20)

        variation = ''.join(
            rng.choice(characters)
            for _ in range(length)
        )

        passwords.append(variation)
        labels.append(2)

    # Create dataframe

    df = pd.DataFrame({
        'password': passwords,
        'strength': labels
    })

    # Character-level TF-IDF

    vectorizer = TfidfVectorizer(
        analyzer='char',
        ngram_range=(2, 4)
    )

    X_text = vectorizer.fit_transform(
        df['password']
    )

    # Extract additional features

    X_features = np.array([
        extract_features(p)
        for p in df['password']
    ])

    # Combine features

    X = hstack([
        X_text,
        csr_matrix(X_features)
    ])

    y = df['strength']

    # Train Random Forest

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight='balanced'
    )

    model.fit(X, y)

    return vectorizer, model


# ==========================================
# 5. LOAD TRAINED MODEL
# ==========================================

st.title("🛡️ AI Password Strength Analyzer")

st.write(
    "Analyze password strength using "
    "Character-Level Machine Learning."
)

try:

    with st.spinner("Initializing AI model..."):

        vectorizer, model = train_model()

    st.success("AI Model is ready!")

except Exception as e:

    st.error("Unable to initialize the AI model.")
    st.exception(e)
    st.stop()


# ==========================================
# 6. PASSWORD INPUT
# ==========================================

password = st.text_input(
    "Enter a sample password:",
    type="password",
    placeholder="Enter a test password"
)


# ==========================================
# 7. PASSWORD PREDICTION
# ==========================================

if password:

    try:

        # Convert character patterns

        X_text = vectorizer.transform([password])

        # Extract password features

        X_features = csr_matrix([
            extract_features(password)
        ])

        # Combine features

        X = hstack([
            X_text,
            X_features
        ])

        # Predict strength

        prediction = model.predict(X)[0]

        probabilities = model.predict_proba(X)[0]

        st.divider()

        st.subheader("🔍 Analysis Result")

        # Display result

        if prediction == 0:

            st.error("🚨 Password Strength: WEAK")

            st.write(
                "The model identifies predictable "
                "patterns in this password."
            )

        elif prediction == 1:

            st.warning("⚠️ Password Strength: MEDIUM")

            st.write(
                "The model identifies some complexity, "
                "but predictable patterns may remain."
            )

        else:

            st.success("✅ Password Strength: STRONG")

            st.write(
                "The model classifies this password "
                "as having a more complex pattern."
            )

        # ==================================
        # 8. CONFIDENCE BREAKDOWN
        # ==================================

        st.subheader("📊 AI Confidence Breakdown")

        metrics_df = pd.DataFrame({

            "Category": [
                "Weak",
                "Medium",
                "Strong"
            ],

            "Confidence Score": [
                f"{prob * 100:.1f}%"
                for prob in probabilities
            ]

        })

        st.table(metrics_df)

        # ==================================
        # 9. QUICK PASSWORD CHECKS
        # ==================================

        st.subheader("🔐 Password Requirements")

        checks = {

            "At least 12 characters":
                len(password) >= 12,

            "Uppercase letter":
                any(c.isupper() for c in password),

            "Lowercase letter":
                any(c.islower() for c in password),

            "Number":
                any(c.isdigit() for c in password),

            "Special character":
                any(not c.isalnum() for c in password)

        }

        for requirement, passed in checks.items():

            if passed:

                st.success("✓ " + requirement)

            else:

                st.warning("✗ " + requirement)

    except Exception as e:

        st.error("An error occurred during prediction.")
        st.exception(e)


# ==========================================
# 10. PROJECT INFORMATION
# ==========================================

st.divider()

st.subheader("About This Project")

st.write("""
This project uses Machine Learning to classify
passwords into three categories:

- Weak
- Medium
- Strong

The model uses TF-IDF character features and
Random Forest Classification.
""")

st.caption(
    "Educational demonstration only. "
    "Do not enter passwords that you actually use. "
    "Model predictions are estimates, not security guarantees."
)
