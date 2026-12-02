import streamlit as st
import pandas as pd
import numpy as np
import random
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from scipy.sparse import hstack,csr_matrix

#Page configuration
st.set_page_config(page_title="AI Password Strength Checker",page_icon="🛡️",layout="centered")

#Custom Character Tokenizer for AI Pattern Detection
def char_tokenizer(password):return[c for c in password]

#Generate synthetic training data
@st.cache_resource
def train_model():

    rng = random.Random(42)

    # YOUR ORIGINAL WEAK PASSWORDS
    weak = [
        '123456', 'password', 'admin', 'qwerty',
        'welcome1', 'letmein', 'iloveyou', 'football',
        'monkey', '111111', 'sunshine', 'princess'
    ]

    # YOUR ORIGINAL MEDIUM PASSWORDS
    medium = [
        'Summer2024!', 'Tiger_99', 'BlueSky#1',
        'CoffeeBreak8', 'Seattle99!', 'Student2025@',
        'Developer#1', 'Password_OK', 'July1995!',
        'AustinTX1'
    ]

    # YOUR ORIGINAL STRONG PASSWORDS
    strong = [
        'k#9P_mZ8$qL', 'vB7*xW!2pQ', '9$mXp!Lq#8',
        'wP!20_zM@1', '8*Lz#Qp&v9', 'mK9!v2&Xp_W',
        'pQ#8!vR9$mX', 'Z9*zP@3q_9x',
        '7$vB!8pKzW#', 'T8*wP!20zM',
        'xhPEhv2008@%fbr'
    ]

    # Keep all original examples
    passwords = weak + medium + strong

    labels = (
        [0] * len(weak) +
        [1] * len(medium) +
        [2] * len(strong)
    )

    # Generate additional weak examples
    weak_words = [
        'password', 'admin', 'qwerty', 'monkey',
        'welcome', 'football', 'sunshine',
        'princess', 'dragon', 'hello'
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
        'Summer', 'Tiger', 'BlueSky', 'CoffeeBreak',
        'Seattle', 'Student', 'Developer',
        'Password', 'July', 'Austin'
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
        string.ascii_letters +
        string.digits +
        "!@#$%^&*_-"
    )

    for _ in range(400):
        length = rng.randint(12, 20)

        variation = ''.join(
            rng.choice(characters)
            for _ in range(length)
        )

        passwords.append(variation)
        labels.append(2)

    # Create training dataframe
    df = pd.DataFrame({
        'password': passwords,
        'strength': labels
    })

    # Character-level TF-IDF
    vectorizer = TfidfVectorizer(
        analyzer='char',
        ngram_range=(2, 4)
    )

    X_text = vectorizer.fit_transform(df['password'])

    # Extract additional password features
    def extract_features(password):
        return [
            len(password),
            sum(c.isupper() for c in password),
            sum(c.islower() for c in password),
            sum(c.isdigit() for c in password),
            sum(not c.isalnum() for c in password),
            len(set(password)) / max(len(password), 1)
        ]

    X_features = np.array([
        extract_features(p)
        for p in df['password']
    ])

    from scipy.sparse import hstack, csr_matrix

    X = hstack([
        X_text,
        csr_matrix(X_features)
    ])

    y = df['strength']

    # Train Random Forest model
    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight='balanced'
    )

    model.fit(X, y)

    return vectorizer, model
