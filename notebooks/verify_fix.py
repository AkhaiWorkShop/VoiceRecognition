
import torch
import torch.nn as nn

MODEL_PATH = "D:/akhai/python/VoiceRecognition/data/saved/model_best.pth"
VOCAB_SIZE = 297
EMBED_DIM = 128

class MultimodalClassifier(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM, hidden_size=128, num_classes=14):
        super().__init__()
        # Audio Branch
        self.audio = nn.Sequential()
        self.audio.add_module('rnn', nn.LSTM(input_size=64, hidden_size=128, num_layers=2, batch_first=True, bidirectional=True))
        
        # Text Branch
        self.text = nn.Sequential()
        self.text.add_module('embed', nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim))
        self.text.add_module('rnn', nn.LSTM(input_size=embed_dim, hidden_size=128, num_layers=1, batch_first=True, bidirectional=True))
        
        # Fusion & FC
        self.fc = nn.Sequential(
            nn.Linear(512, 256), # 128*2 (audio) + 128*2 (text)
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, audio_x, text_x):
        # Audio
        a_out, _ = self.audio.rnn(audio_x)
        a_hidden = a_out[:, -1, :] # Last hidden state
        
        # Text
        t_emb = self.text.embed(text_x)
        t_out, _ = self.text.rnn(t_emb)
        t_hidden = t_out[:, -1, :]
        
        # Fusion
        combined = torch.cat((a_hidden, t_hidden), dim=1)
        return self.fc(combined)

try:
    model = MultimodalClassifier()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
    model.eval()
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
