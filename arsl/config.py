from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "cache"
VOCAB_PATH = ROOT / "vocabulary.json"
DATA_PATH = DATA_DIR / "landmarks.csv"
MODEL_PATH = MODELS_DIR / "sign_model.joblib"
DATASET_MODEL_PATH = MODELS_DIR / "dataset_model.joblib"   # trained on the public ArSL21L letters
LETTERS_VOCAB_PATH = ROOT / "vocabulary_letters.json"

NUM_LANDMARKS = 21
HAND_DIM = NUM_LANDMARKS * 3          # 63 numbers per hand
FEATURE_DIM = HAND_DIM * 2 + 3        # two hand slots + relative wrist offset = 129

SAMPLES_PER_TAKE = 120                # frames recorded per take (about 4 s)
MIN_CONFIDENCE = 0.70                 # below this the frame is ignored
SMOOTH_WINDOW = 12                    # frames in the voting window
HOLD_FRAMES = 9                       # frames a sign must win to be accepted
