import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader

def prepare_voice_data(file_path):
    waveform, sample_rate = torchaudio.load(file_path)
    target_length = sample_rate * 3
    if waveform.shape[1] > target_length:
        waveform = waveform[:, :target_length]
    else:
        pad_amount = target_length - waveform.shape[1]
        waveform = F.pad(waveform, (0, pad_amount))
    transform = T.MelSpectrogram(sample_rate=sample_rate, n_mels=40)
    mel_spec = transform(waveform)
    return T.AmplitudeToDB()(mel_spec)

class VoiceDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = ['me', 'unknown']
        self.file_list = []
        for i, cls in enumerate(self.classes):
            path = os.path.join(root_dir, cls)
            if os.path.exists(path):
                for f in os.listdir(path):
                    if f.endswith('.wav'):
                        self.file_list.append((os.path.join(path, f), i))

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path, label = self.file_list[idx]
        features = prepare_voice_data(file_path)
        return features, label

class VoiceNet(nn.Module):
    def __init__(self):
        super(VoiceNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 10 * 37, 128)
        self.fc2 = nn.Linear(128, 2)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

dataset = VoiceDataset(r'F:\VOICEAI\voice_data')
voice_loader = DataLoader(dataset, batch_size=4, shuffle=True)
model = VoiceNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(f"✅ Found {len(dataset)} .wav files. Training now...")
for epoch in range(10):
    total_loss = 0
    for features, labels in voice_loader:
        features = features.unsqueeze(1) 
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/10 | Loss: {total_loss/len(voice_loader):.4f}")

torch.save(model.state_dict(), "my_voice_model.pth")
print("🔥 Done! Model saved to your F: drive.")