"""
Mental Health Crisis Detection - labeling and text-cleaning rules

Pure functions shared by preprocessing.py, kept separate so they can be unit tested
without loading the datasets.
"""

import re

SEVERITY_MAPPING = {
    0: "No Risk",
    1: "Mild Risk",
    2: "Moderate Risk",
    3: "High Risk",
}

# Severity keywords based on clinical mental health indicators
SEVERITY_KEYWORDS = {
    'high_risk': [
        r'\bsuicid',
        r'\bkill myself\b',
        r'\bend my life\b',
        r'\bwant to die\b',
        r'\bending it all\b',
        r'\bno reason to live\b',
        r'\bself.harm\b',
        r'\bharm myself\b',
        r'\bcut myself\b',
        r'\boverdose\b'
    ],
    'moderate_risk': [
        r'\bsevere depression\b',
        r'\bhopeless',
        r'\bworthless',
        r'\bcan.t cope\b',
        r'\bcan.t go on\b',
        r'\bgiving up\b',
        r'\bno point\b',
        r'\bnumb\b',
        r'\bempty inside\b',
        r'\bnothing matters\b',
        r'\bpanic attack',
        r'\bbreakdown\b'
    ],
    'mild_risk': [
        r'\bdepressed\b',
        r'\bdepress',
        r'\banxious\b',
        r'\banxiety\b',
        r'\bworried\b',
        r'\bstressed\b',
        r'\bsad\b',
        r'\blonely\b',
        r'\bunhappy\b',
        r'\bdown\b',
        r'\bmental health\b',
        r'\btherapy\b',
        r'\bmedication\b'
    ]
}


def classify_severity(text, original_label):
    """
    Classify text into 4 severity levels:
    0 = No risk (original label was 0)
    1 = Mild risk (mentions depression/anxiety without severe symptoms)
    2 = Moderate risk (severe symptoms, hopelessness)
    3 = High risk (suicidal ideation or self-harm)
    """

    # If original label is 0 (no mental health issue), keep it as 0
    if original_label == 0:
        return 0

    # Convert to lowercase for matching
    text_lower = text.lower()

    # Check for high risk indicators first (highest priority)
    for pattern in SEVERITY_KEYWORDS['high_risk']:
        if re.search(pattern, text_lower):
            return 3

    # Check for moderate risk indicators
    for pattern in SEVERITY_KEYWORDS['moderate_risk']:
        if re.search(pattern, text_lower):
            return 2

    # Check for mild risk indicators
    for pattern in SEVERITY_KEYWORDS['mild_risk']:
        if re.search(pattern, text_lower):
            return 1

    # If label was 1 but no specific keywords found, default to mild
    return 1


def preprocess_text(text):
    """
    Clean and preprocess text data
    Steps:
    1. Convert to lowercase
    2. Remove URLs
    3. Remove mentions (@username)
    4. Remove hashtag symbols but keep text
    5. Remove special characters and numbers
    6. Remove extra whitespace
    """

    # Convert to string
    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove mentions
    text = re.sub(r'@\w+', '', text)

    # Remove hashtag symbols but keep the text
    text = re.sub(r'#', '', text)

    # Remove special characters and numbers but keep spaces and basic punctuation
    text = re.sub(r'[^a-z\s.,!?]', '', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text
