# app.py
import streamlit as st
import pickle
import numpy as np
import re
import os
from typing import List, Dict, Tuple
import sys

# ==================== CRITICAL: DEFINE CUSTOM NB CLASS FIRST ====================
class MultinomialNaiveBayes:
	def __init__(self, smoothing):
		self.class_priors = None
		self.likelihoods = None
		self.classes = None
		self.smoothing = smoothing

	def fit(self, X, y):
		n_samples, n_features = X.shape
		self.classes = np.unique(y)
		n_classes = len(self.classes)
		self.class_priors = np.zeros(n_classes, dtype=np.float64)
		self.likelihoods = np.zeros((n_classes, n_features), dtype=np.float64)
		
		for idx, cls in enumerate(self.classes):
			X_cls = X[y == cls]
			self.class_priors[idx] = X_cls.shape[0] / n_samples
			self.likelihoods[idx, :] = (X_cls.sum(axis=0) + self.smoothing) / (
				X_cls.sum() + self.smoothing * n_features
			)
	
	def predict(self, X):
		log_priors = np.log(self.class_priors)
		log_likelihoods = np.log(self.likelihoods)
		log_posteriors = X @ log_likelihoods.T + log_priors
		return self.classes[np.argmax(log_posteriors, axis=1)]

# ==================== STEMING SETUP (INDONESIAN) ====================
try:
	from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
	factory = StemmerFactory()
	stemmer = factory.create_stemmer()
	STEMMER_AVAILABLE = True
except ImportError:
	STEMMER_AVAILABLE = False
	st.warning("""
	⚠️ **Sastrawi stemmer not installed!**  
	Install for accurate Indonesian stemming:  
	```bash
	pip install PySastrawi
	```  
	Using basic tokenization instead (may reduce accuracy).
	""")

# ==================== TEXT PREPROCESSING ====================
def preprocess_text_to_tokens(text: str) -> List[str]:
	"""
	Convert raw text → cleaned tokens (matching training pipeline)
	CRITICAL: Must replicate EXACT steps used during training
	"""
	# Lowercase and clean
	text = text.lower()
	text = re.sub(r'http\S+|www.\S+', '', text)      # Remove URLs
	text = re.sub(r'<[^>]+>', '', text)               # Remove HTML
	text = re.sub(r'[^a-z0-9\s]', ' ', text)          # Keep only alphanum + space
	text = re.sub(r'\s+', ' ', text).strip()          # Normalize whitespace
	
	# Tokenize
	tokens = text.split()
	
	# Stem if available (INDONESIAN)
	if STEMMER_AVAILABLE:
		tokens = [stemmer.stem(token) for token in tokens]
	else:
		# Fallback: remove common Indonesian affixes manually
		def simple_stem(word):
			prefixes = ['me', 'mem', 'men', 'meng', 'di', 'ter', 'ke', 'se']
			suffixes = ['an', 'i', 'kan']
			for pref in prefixes:
				if word.startswith(pref) and len(word) > len(pref) + 2:
					word = word[len(pref):]
					break
			for suff in suffixes:
				if word.endswith(suff) and len(word) > len(suff) + 2:
					word = word[:-len(suff)]
					break
			return word
		tokens = [simple_stem(t) for t in tokens]
	
	return tokens

# ==================== TF-IDF TRANSFORMATION ====================
def transform_single_document(
	tokens: List[str],
	vocab: Dict[str, int],
	idf_dict: Dict[str, float]
	) -> np.ndarray:
	"""
	Convert single document tokens → dense TF-IDF vector
	Shape: (1, n_vocab) - compatible with NB model
	"""
	n_vocab = len(vocab)
	if not tokens:
		return np.zeros((1, n_vocab))
	
	# Compute term frequencies (normalized)
	term_counts = {}
	for token in tokens:
		if token in vocab:  # Only consider terms in training vocab
			term_counts[token] = term_counts.get(token, 0) + 1
	
	total_terms = len([t for t in tokens if t in vocab])
	if total_terms == 0:
		return np.zeros((1, n_vocab))
	
	# Build dense vector
	vector = np.zeros(n_vocab)
	for term, count in term_counts.items():
		if term in idf_dict:  # Should always be true
			tf = count / total_terms
			tfidf_val = tf * idf_dict[term]
			vector[vocab[term]] = tfidf_val
	
	return vector.reshape(1, -1)

# ==================== MODEL LOADING ====================
@st.cache_resource
def load_artifacts(artifacts_path: str = "artifacts.pkl"):
	"""Load model artifacts with validation"""
	if not os.path.exists(artifacts_path):
		st.error(f"""
		❌ **Artifacts file not found!**  
		Expected path: `{artifacts_path}`  
		
		**To fix:**
		1. Train your model and save artifacts:
		```python
		artifacts = {{
			'vocab': vocab,          # Dict[str, int]
			'idf': idf_dict,         # Dict[str, float]
			'model': model,          # MultinomialNaiveBayes instance
			'metadata': {{
				'smoothing': 1.0,
				'vocab_size': len(vocab),
				'classes': model.classes.tolist()
			}}
		}}
		with open('artifacts.pkl', 'wb') as f:
			pickle.dump(artifacts, f)
		```
		2. Place file in same directory as this app
		""")
		st.stop()
	
	try:
		with open(artifacts_path, 'rb') as f:
			artifacts = pickle.load(f)
		
		# Validate required keys
		required = ['vocab', 'idf', 'model']
		missing = [k for k in required if k not in artifacts]
		if missing:
			raise ValueError(f"Missing keys in artifacts: {missing}")
		
		# Validate model type
		if not isinstance(artifacts['model'], MultinomialNaiveBayes):
			raise TypeError("Model is not MultinomialNaiveBayes instance")
		
		st.success(f"""
		✅ Artifacts loaded successfully!  
		• Vocabulary size: {len(artifacts['vocab']):,} terms  
		• Classes: {artifacts['model'].classes.tolist()}  
		• Smoothing: {artifacts['model'].smoothing}
		""")
		return artifacts
	
	except Exception as e:
		st.error(f"""
		❌ **Error loading artifacts:**  
		`{str(e)}`  
		
		**Common fixes:**
		- Verify artifacts.pkl was created with SAME MultinomialNaiveBayes class definition
		- Ensure Python/pickle versions match training environment
		- Check file isn't corrupted (retrain if needed)
		""")
		st.code(f"Error type: {type(e).__name__}", language="python")
		st.stop()

# ==================== STREAMLIT UI ====================
st.set_page_config(
    page_title="Tweet - Hatred Detector",
    page_icon="🇮🇩",
    layout="centered"
)

# Header with Indonesian flag
st.markdown("""
<div style="text-align: center; padding: 10px; background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); border-radius: 10px; margin-bottom: 20px;">
    <h1 style="color: white; margin: 0;">Tweet - Hatred Classifier</h1>
    <p style="color: rgba(255,255,255,0.9); margin: 5px 0 0 0;">
        Powered by Custom Multinomial Naive Bayes + TF-IDF
    </p>
</div>
""", unsafe_allow_html=True)

# Load artifacts (cached)
artifacts = load_artifacts("artifacts.pkl")
vocab = artifacts['vocab']
idf_dict = artifacts['idf']
model = artifacts['model']
metadata = artifacts.get('metadata', {})

# Sidebar info
with st.sidebar:
	st.title("⚙️ Model Details")
	st.metric("Vocabulary Size", f"{len(vocab):,}")
	st.metric("Classes", len(model.classes))
	st.metric("Smoothing", model.smoothing)
	
	if 'classes' in metadata:
		st.subheader("Class Labels")
		for cls in metadata['classes']:
			st.code(f"• {cls}")
	
	st.divider()
	st.subheader("ℹ️ How It Works")
	st.markdown("""
	1. Text → Cleaned tokens  
	2. Tokens → Stemmed (Sastrawi)  
	3. TF-IDF vectorization  
	4. Naive Bayes prediction  
	""")
	
	if not STEMMER_AVAILABLE:
		st.warning("⚠️ Basic stemming only (install PySastrawi for accuracy)")

# Main content
st.subheader("📝 Enter Indonesian Text to Classify")
user_input = st.text_area(
	"Input Text",
	height=150,
	placeholder="Contoh: Saya sangat suka produk ini! Pengiriman cepat dan kualitas bagus...",
	help="Teks dalam bahasa Indonesia akan dianalisis sentimennya"
)

col1, col2 = st.columns([1, 4])
with col1:
   	 predict_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)
with col2:
	if st.button("🗑️ Clear", use_container_width=True):
		st.rerun()

# ==================== PREDICTION LOGIC ====================
if predict_btn:
	if not user_input.strip():
		st.warning("⚠️ Silakan masukkan teks terlebih dahulu!")
		st.stop()
	
	with st.spinner("🧠 Memproses teks..."):
		# Step 1: Preprocess to tokens
		tokens = preprocess_text_to_tokens(user_input)
		
		if not tokens:
			st.error("❌ Tidak ada token valid setelah preprocessing. Coba teks lain.")
			st.stop()
		
		# Step 2: Transform to TF-IDF vector
		try:
			X_input = transform_single_document(tokens, vocab, idf_dict)
		except Exception as e:
			st.error(f"❌ TF-IDF transformation error: {str(e)}")
			st.stop()
		
		# Step 3: Predict
		try:
			prediction = model.predict(X_input)[0]
			
			# Calculate confidence (approximate)
			log_priors = np.log(model.class_priors)
			log_likelihoods = np.log(model.likelihoods)
			log_posteriors = X_input @ log_likelihoods.T + log_priors
			posteriors = np.exp(log_posteriors - np.max(log_posteriors))
			posteriors = posteriors / posteriors.sum()
			confidence = np.max(posteriors) * 100
			
		except Exception as e:
			st.error(f"❌ Prediction error: {str(e)}")
			st.code(f"Error type: {type(e).__name__}", language="python")
			st.stop()
    
    # ==================== DISPLAY RESULTS ====================
	st.success("✅ Analisis Selesai!")
	
	# Result card with Indonesian labels
	label_map = {
		'agama': ("❌ Menyindir Agama", "#ff4444"),
		'ras': ("❌ Menyindir Ras", "#ff4444"),
		'netral': ("✅ Netral", "#00c853")
	}
	label_text, label_color = label_map.get(prediction, (f"Kelas {prediction}", "#4285f4"))
	
	st.markdown(f"""
	<div style="background: {label_color}15; border-left: 4px solid {label_color}; padding: 15px; border-radius: 0 8px 8px 0; margin: 20px 0;">
		<h2 style="margin: 0; color: {label_color};">{label_text}</h2>
		<p style="margin: 8px 0 0 0; color: #555; font-size: 1.1em;">
			Keyakinan: <strong>{confidence:.1f}%</strong>
		</p>
	</div>
	""", unsafe_allow_html=True)
    
    # Details expander
	with st.expander("🔍 Detail Pemrosesan"):
		col_a, col_b = st.columns(2)
		
		with col_a:
			st.markdown("**Teks Asli:**")
			st.text_area("Original", user_input, height=100, disabled=True)
			
			st.markdown("**Token yang Diproses:**")
			st.code(f"{len(tokens)} token: {', '.join(tokens[:15])}{'...' if len(tokens) > 15 else ''}")
		
		with col_b:
			st.markdown("**Vektor TF-IDF:**")
			st.write(f"Dimensi: `{X_input.shape[1]:,}` fitur")
			st.write(f"Fitur non-nol: `{np.count_nonzero(X_input):,}`")
			
			if 'classes' in metadata:
				st.markdown("**Probabilitas Kelas:**")
				prob_data = {
					"Kelas": [str(c) for c in model.classes],
					"Probabilitas": [f"{p*100:.1f}%" for p in posteriors[0]]
				}
				st.table(prob_data)
    
    # Save to history
	if "prediction_history" not in st.session_state:
		st.session_state.prediction_history = []
	
	st.session_state.prediction_history.append({
		"text": user_input[:40] + "..." if len(user_input) > 40 else user_input,
		"prediction": label_text,
		"confidence": f"{confidence:.1f}%",
		"timestamp": st.session_state.get("run_timestamp", "now")
	})

# ==================== PREDICTION HISTORY ====================
if st.session_state.get("prediction_history"):
	st.divider()
	st.subheader("📜 Riwayat Analisis")
	
	history = st.session_state.prediction_history[-5:]  # Last 5
	for i, item in enumerate(reversed(history), 1):
		icon = "✅" if "Positif" in item["prediction"] else "❌"
		st.markdown(
			f"{icon} **{item['prediction']}** ({item['confidence']}) - "
			f"`{item['text']}`"
		)
	
	if st.button("🗑️ Hapus Riwayat", key="clear_history"):
		st.session_state.prediction_history = []
		st.rerun()

# ==================== FOOTER ====================
st.divider()
st.caption("""
💡 **Catatan Penting**  
• Preprocessing HARUS sama dengan saat pelatihan (stemming, cleaning)  
• Kata di luar vocabulary latihan diabaikan (OOV)  
• Untuk akurasi maksimal: Install `PySastrawi` untuk stemming Bahasa Indonesia  
• Model disimpan sebagai `artifacts.pkl` berisi: vocab, idf_dict, dan model  
""")