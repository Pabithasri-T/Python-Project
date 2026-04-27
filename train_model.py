"""
train_model.py
--------------
Trains a Logistic Regression fake-news classifier with TF-IDF features.
Run once before starting the Flask app:
    python train_model.py
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)

warnings.filterwarnings('ignore')
os.makedirs('model', exist_ok=True)

# ------------------------------------------------
#  Synthetic training corpus
# ------------------------------------------------
FAKE_SAMPLES = [
    "SHOCKING: Scientists confirm 5G towers are secretly controlling human brains through fluoride in tap water. Government refuses to comment on this bombshell revelation!",
    "BREAKING: Politician caught on hidden camera admitting election was rigged by deep state operatives using secret algorithm embedded in voting machines.",
    "MIRACLE CURE doctors don't want you to know: drinking bleach mixed with lemon juice cures cancer in 3 days, Big Pharma suppresses the truth!",
    "ALIEN INVASION confirmed by NASA insider - UFO fleet spotted near Mars preparing to attack Earth. Mainstream media BLACKOUT ordered by globalists.",
    "Exclusive: Leaked documents prove Bill Gates microchipped millions through COVID vaccines to track and control population movements via satellites.",
    "EXPOSED: The moon landing was filmed in a Hollywood studio by Stanley Kubrick - newly declassified CIA files reveal the truth after 50 years.",
    "URGENT WARNING: New law being passed in secret will allow government to seize your bank accounts and home without notice starting next month!",
    "Bombshell report: Chemtrails confirmed to contain mind-control chemicals sprayed daily by military planes - whistleblower speaks out for the first time.",
    "Celebrities are being replaced by clones according to Hollywood insider - the real stars were killed and replaced years ago by the elite.",
    "SECRET AGENDA EXPOSED: The New World Order is planning a global blackout to reset society and usher in a cashless one-world government by 2025.",
    "Doctors silenced for revealing that common pain reliever secretly causes infertility - pharmaceutical companies bribe FDA to keep it on shelves.",
    "HOAX EXPOSED: Climate change is a trillion-dollar scam invented by globalists to impose carbon taxes and destroy the middle class permanently.",
    "Retired general confirms military has alien technology hidden in underground bases - reverse engineering of crashed UFOs powers secret weapons programs.",
    "Facebook CEO admits in private meeting that the social network was designed to harvest souls through subliminal messaging embedded in blue light.",
    "SHOCK POLL: 97% of Americans want to abolish the government but mainstream media refuses to report the truth about this massive silent majority.",
    "Scientists FIRED for proving that eating chocolate every day reverses ageing by 30 years - chocolate companies pay billions to suppress findings.",
    "LEAKED AUDIO: World leaders discuss depopulation agenda at secret Bilderberg meeting - plan to reduce global population by 90% revealed!",
    "Whistleblower reveals major airline secretly testing passengers with experimental gas in cabin air to study social compliance for future lockdowns.",
    "BOMBSHELL: Supreme Court judge found murdered after agreeing to expose Deep State - death ruled suicide despite no weapon found at scene.",
    "WARNING: New smart meters are actually surveillance devices recording every conversation in your home and transmitting data to government agencies.",
    "Sources close to the White House say the president has been replaced by a body double after mysterious disappearance last week - media silent.",
    "BREAKING: Fluoride in water now linked to IQ reduction - government adds it intentionally to keep population docile and easy to control.",
    "Secret society member confesses on deathbed: Hollywood pedophile ring runs global child trafficking network protected by top politicians and billionaires.",
    "Scientist who discovered cure for Alzheimer's disease found dead hours before announcing breakthrough - Big Pharma suspected in cover-up murder.",
    "CRITICAL ALERT: New vaccine contains nanotechnology that harvests your DNA and sells it to Chinese government - don't let them inject your children!",
    "Explosive evidence: Major terrorist attack was staged by government operatives using crisis actors - families of victims are all paid performers.",
    "Mainstream doctors LYING about diabetes cure - simple herb found in your garden eliminates type 2 diabetes permanently in two weeks flat!",
    "EXPOSED: Popular children's cartoon contains satanic symbols designed to corrupt young minds - illuminati agenda hidden in plain sight for decades.",
    "Breaking news the media won't cover: Thousands of doctors sign petition saying masks cause brain damage from oxygen deprivation within minutes.",
    "Secret Pentagon files reveal plans for martial law in all major US cities - military units pre-positioned, FEMA camps fully staffed and ready.",
    "Top virologist silenced after proving COVID was engineered in a lab funded secretly by the government to trigger population control measures.",
    "MUST SHARE: New bill will ban cash transactions over $10 permanently by next year - this is how they enslave everyone in the digital system.",
    "Exposed: Mainstream media anchors are reading from the exact same script provided by one secret organization that controls all news narratives.",
    "Scientists find microplastics were deliberately introduced into ocean water by globalists to sterilize the population over the next generation.",
    "Former CIA agent reveals all major school shootings were false flag events orchestrated to justify gun confiscation from American citizens.",
]

REAL_SAMPLES = [
    "The Federal Reserve raised interest rates by 25 basis points on Wednesday, citing persistent inflation concerns and a tight labour market in its policy statement.",
    "Scientists at Johns Hopkins University published findings in Nature showing a new protein biomarker may enable earlier detection of Alzheimer's disease in high-risk patients.",
    "The United Nations Security Council convened an emergency session Thursday to discuss escalating tensions along the disputed border region amid renewed military activity.",
    "Apple reported quarterly revenue of $94.8 billion, beating analyst expectations, driven by strong iPhone 15 sales and record-breaking Services segment performance.",
    "A federal judge ruled the proposed merger between the two largest health insurance companies would violate antitrust law and harm competition in key markets.",
    "NASA's Artemis programme successfully completed a critical heat shield test ahead of the planned crewed lunar orbit mission scheduled for late 2025.",
    "The World Health Organization updated its guidance on antibiotic resistance, urging member states to implement stricter prescription protocols to combat superbugs.",
    "Floods triggered by record monsoon rainfall have displaced over two million people across Bangladesh and northeastern India, prompting international aid appeals.",
    "The European Central Bank held interest rates steady at its monthly meeting, signalling a cautious approach as the eurozone economy shows mixed recovery signals.",
    "Stanford researchers developed a new solar cell material achieving 33% efficiency in laboratory conditions, a significant step toward cheaper renewable energy.",
    "Congress passed a bipartisan infrastructure bill allocating $110 billion for road and bridge repairs, the largest such investment in more than a decade.",
    "The International Monetary Fund revised its global growth forecast downward to 2.8% for 2025, citing geopolitical uncertainty and tightening financial conditions.",
    "Archaeologists in Egypt uncovered a previously unknown burial chamber near Luxor containing artefacts that may shed new light on the Late Period dynasty.",
    "The Supreme Court heard oral arguments in a landmark case that could determine the future scope of executive agency regulatory authority under federal law.",
    "Health officials confirmed measles cases have risen sharply in under-vaccinated communities across three states, prompting public health emergency declarations.",
    "Tesla announced plans to build a new Gigafactory in Mexico, creating an estimated 40,000 jobs and significantly expanding its North American production capacity.",
    "Researchers at MIT published a study demonstrating a machine learning model that can predict heart attack risk five years in advance with 85% accuracy.",
    "The Senate confirmed the new Secretary of State in a bipartisan 72-28 vote following weeks of hearings focused on foreign policy priorities and diplomatic strategy.",
    "Global temperatures in March 2025 were the highest ever recorded for that month, according to data released by the European climate monitoring service Copernicus.",
    "The Federal Aviation Administration grounded a fleet of Boeing aircraft for inspection after cracks were discovered in a structural component during routine maintenance.",
    "A new study published in The Lancet found regular moderate exercise reduces dementia risk by up to 35% in adults over 60, analysed across 12 countries.",
    "The G20 summit concluded with a joint communique pledging increased financial support for developing nations facing debt distress and climate adaptation costs.",
    "Prosecutors filed charges against a former bank executive for securities fraud, alleging he misled investors about the institution's exposure to subprime mortgage assets.",
    "The Census Bureau released data showing the US population grew by 1.2 million over the past year, driven primarily by immigration rather than natural increase.",
    "Astronomers using the James Webb Space Telescope detected water vapour in the atmosphere of an exoplanet 120 light years away, fuelling speculation about habitability.",
    "The FDA approved a new class of antibiotics targeting drug-resistant bacteria, the first novel antibiotic mechanism to receive regulatory clearance in over 30 years.",
    "Major automakers announced plans to invest a combined $500 billion in electric vehicle production and battery research through 2030 to meet tightening emissions standards.",
    "The Olympic Committee confirmed Brisbane will host the 2032 Summer Games, with construction works for the athletes village and new venues now underway.",
    "Research published in Science shows deep-sea mining operations could destroy unique ecosystems before they are even fully catalogued by marine biologists.",
    "The president signed an executive order establishing new cybersecurity standards for critical infrastructure, following a series of ransomware attacks on water utilities.",
    "Inflation fell to 3.1% in March according to the latest Consumer Price Index report, down from 3.5% the prior month, driven by falling energy prices.",
    "A bipartisan Senate committee released a 400-page report on AI regulation, recommending mandatory transparency disclosures for large language model developers.",
    "The European Union announced a landmark agreement on digital services taxation that will apply uniformly to technology companies operating across member states.",
    "Public health researchers confirmed a new mpox variant was detected in three countries, prompting the WHO to convene an emergency review committee.",
    "Volkswagen reported a 12% decline in quarterly profit, citing weak demand in China and higher costs associated with its electric vehicle transition programme.",
]

def build_dataset():
    texts  = FAKE_SAMPLES + REAL_SAMPLES
    labels = [0] * len(FAKE_SAMPLES) + [1] * len(REAL_SAMPLES)
    # Simple augmentation: drop first 2 words
    aug_t, aug_l = [], []
    for t, l in zip(texts, labels):
        words = t.split()
        if len(words) > 8:
            aug_t.append(' '.join(words[2:]))
            aug_l.append(l)
    texts  += aug_t
    labels += aug_l
    df = pd.DataFrame({'text': texts, 'label': labels})
    return df.sample(frac=1, random_state=42).reset_index(drop=True)

DATASET_PATH = 'dataset/news.csv'

print("[INFO] Loading dataset ...")
if os.path.exists(DATASET_PATH):
    df = pd.read_csv(DATASET_PATH)
    text_col  = next((c for c in df.columns if c.lower() in ('text','title','content','body')),  df.columns[0])
    label_col = next((c for c in df.columns if c.lower() in ('label','fake','class','target')), df.columns[-1])
    df = df[[text_col, label_col]].dropna()
    df.columns = ['text', 'label']
    unique_vals = df['label'].unique()
    if any(isinstance(v, str) for v in unique_vals):
        df['label'] = df['label'].str.upper().map({'FAKE': 0, 'REAL': 1})
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    print(f"[INFO] Loaded {len(df):,} rows from {DATASET_PATH}")
else:
    print("[INFO] No dataset/news.csv found - using built-in synthetic corpus ...")
    df = build_dataset()
    print(f"[INFO] Synthetic dataset: {len(df)} samples")

print(f"\n[INFO] Label distribution:\n{df['label'].value_counts().to_string()}")

# ------------------------------------------------
#  Train / Test split
# ------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

print("\n[INFO] Fitting TF-IDF vectoriser ...")
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words='english',
    sublinear_tf=True,
    min_df=1,
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

print("[INFO] Training Logistic Regression model ...")
model = LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=42)
model.fit(X_train_vec, y_train)

# ------------------------------------------------
#  Evaluate
# ------------------------------------------------
y_pred = model.predict(X_test_vec)
acc    = accuracy_score(y_test, y_pred)

print(f"\n[RESULT] Accuracy : {acc * 100:.2f}%")
print("\n[RESULT] Classification Report:")
print(classification_report(y_test, y_pred, target_names=['FAKE', 'REAL']))
print("[RESULT] Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ------------------------------------------------
#  Save model artefacts
# ------------------------------------------------
with open('model/fake_news_model.pkl',  'wb') as f:
    pickle.dump(model, f)
with open('model/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("\n[DONE] Model saved  -> model/fake_news_model.pkl")
print("[DONE] Vectoriser   -> model/tfidf_vectorizer.pkl")
print("[DONE] Training complete! Run: python app.py")
