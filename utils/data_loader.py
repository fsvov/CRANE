import os
import torch
import torchaudio
from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import random
import nltk
import jieba
_nltk_path = os.environ.get('NLTK_DATA', os.path.expanduser('~/nltk_data'))
if os.path.isdir(_nltk_path):
    nltk.data.path.insert(0, _nltk_path)
from nltk.corpus import wordnet

def random_word_insertion(words, seed = 42):
    random.seed(seed)
    random_word = random.choice(words)
    synonyms = wordnet.synsets(random_word)
    if not synonyms:
        return None
    synonym = synonyms[0].lemmas()[0].name()
    return synonym
def synonym_replacement(text, n, seed = 42):
    random.seed(seed)
    words = text.split()
    new_words = words.copy()
    random_word_list = list(set([word for word in words if wordnet.synsets(word)]))
    random.shuffle(random_word_list)
    num_replaced = 0
    for random_word in random_word_list:
        synonyms = wordnet.synsets(random_word)
        if synonyms:
            synonym = synonyms[0].lemmas()[0].name()
            new_words = [synonym if word == random_word else word for word in new_words]
            num_replaced += 1
        if num_replaced >= n:
            break
    return ' '.join(new_words)
def random_insertion(text, n, seed = 42):
    random.seed(seed)
    words = text.split()
    for _ in range(n):
        new_word = random_word_insertion(words)
        if new_word:
            words.insert(random.randint(0, len(words)), new_word)
    return ' '.join(words)
def random_deletion(text, seed=42):
    random.seed(seed)
    words = text.split()
    if len(words) == 1:
        return text
    index_to_delete = random.randint(0, len(words) - 1)
    new_sentence = [word for i, word in enumerate(words) if i != index_to_delete]
    return ' '.join(new_sentence)

def add_gaussian_noise(audio, std=0.005, seed = 42):
    """Add Gaussian noise to the audio."""
    torch.manual_seed(seed)
    noise = torch.randn_like(audio) * std
    return audio + noise
def random_volume_adjustment(audio, seed = 42, min_gain=0.9, max_gain=1.1):
    """Randomly adjust the volume of the audio."""
    random.seed(seed)
    gain = random.uniform(min_gain, max_gain)
    return audio * gain
def time_masking(audio, max_mask_length=100,seed = 42):
    """Apply time masking to the audio."""
    if len(audio) < max_mask_length:
        return audio
    random.seed(seed)
    start = random.randint(0, len(audio) - max_mask_length)
    audio[start:start + max_mask_length] = 0
    return audio
def frequency_masking(audio, max_mask_length=1600, seed = 42):
    """Apply frequency masking to the audio (simulated on the audio tensor)."""
    length = audio.size(-1)
    if length < max_mask_length:
        return audio
    random.seed(seed)
    start = random.randint(0, length - max_mask_length)
    audio[:, start:start + max_mask_length] = 0
    return audio
def random_crop(audio, crop_length=2000,seed = 42):
    """Randomly crop the audio."""
    if len(audio) <= crop_length:
        return audio
    random.seed(seed)
    start = random.randint(0, len(audio) - crop_length)
    return audio[start:start + crop_length]
def augment_text(text):
    text = synonym_replacement(text, 1)
    return text
def augment_audio(audio, sample_rate=16000):
    """Apply a series of audio augmentations."""
    audio = random_volume_adjustment(audio, 42, min_gain=0.9, max_gain=1.1)
    return audio

class Dataset_mosi(torch.utils.data.Dataset):
    def __init__(self, csv_path, audio_directory, mode, augment):
        df = pd.read_csv(csv_path, dtype={"clip_id": str})
        df = df[df['mode']==mode].sort_values(by=['video_id','clip_id']).reset_index()
        self.augment = augment
        self.targets_M = df['label']
        df['text'] = df['text'].str[0]+df['text'].str[1::].apply(lambda x: x.lower())
        self.texts = df['text']
        self.tokenizer = AutoTokenizer.from_pretrained("roberta-large")
        self.audio_file_paths = []
        self.audio_file_aguments_output_path = []
        for i in range(0,len(df)):
            file_name = str(df['video_id'][i])+'/'+str(df['clip_id'][i])+'.wav'
            file_path = audio_directory + "/" + file_name
            self.audio_file_paths.append(file_path)
        self.feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=True)
        self.video_id = df['video_id']
        self.clip_id = df['clip_id']
    def __getitem__(self, index):
        text = str(self.texts[index])
        sound, sample_rate = torchaudio.load(self.audio_file_paths[index])
        if self.augment:
            text = augment_text(text)
            sound = augment_audio(sound, sample_rate)
        soundData = torch.mean(sound, dim=0, keepdim=False)
        tokenized_text = self.tokenizer(
                text,            
                max_length = 96,
                padding = "max_length",
                truncation = True,
                add_special_tokens = True,
                return_attention_mask = True            
            )
        features = self.feature_extractor(soundData, sampling_rate=16000, max_length=96000, return_attention_mask=True, truncation=True, padding="max_length")
        audio_features = torch.tensor(np.array(features['input_values']), dtype=torch.float32).squeeze()
        audio_masks = torch.tensor(np.array(features['attention_mask']), dtype=torch.long).squeeze()
        return {
                "text_tokens": torch.tensor(tokenized_text["input_ids"], dtype=torch.long),
                "text_masks": torch.tensor(tokenized_text["attention_mask"], dtype=torch.long),
                "audio_inputs": audio_features,
                "audio_masks": audio_masks,
                "targets": torch.tensor(self.targets_M[index], dtype=torch.float),
                }
    def __len__(self):
        return len(self.targets_M)

def random_mask_sims(sentence, p=0.3):
    words = jieba.lcut(sentence)
    return ''.join(word if random.random() > p else '[MASK]' for word in words)

def augment_text_sims(text):
    return random_mask_sims(text)

def augment_audio_sims(audio):
    return time_masking(audio, max_mask_length=100)

_sims_tokenizer = None  # ponytail: lazy load so MOSI/MOSEI imports don't need zh tokenizer

class Dataset_sims(torch.utils.data.Dataset):
    def __init__(self, csv_path, audio_dir, mode, augment=False):
        global _sims_tokenizer
        if _sims_tokenizer is None:
            _sims_tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
        self.tokenizer = _sims_tokenizer
        self.augment = augment
        df = pd.read_csv(csv_path)
        self.df = df[df["mode"] == mode].sort_values(
            by=["video_id", "clip_id"]
        ).reset_index(drop=True)
        self.audio_dir = audio_dir
        self.targets_M = self.df["label"].values.astype(float)
        self.video_ids = self.df["video_id"].astype(str).tolist()
        self.clip_ids = self.df["clip_id"].astype(str).tolist()
        self.texts = self.df["text"].astype(str).tolist()
        self.feature_extractor = Wav2Vec2FeatureExtractor(
            feature_size=1, sampling_rate=16000,
            padding_value=0.0, do_normalize=True, return_attention_mask=True,
        )
        self.max_length_audio = 96000
        self.max_length_text = 64

        self._cache = None
        self._mask_token_id = 103
        self._build_cache()

    def _build_cache(self):
        """Pre-compute all text token ids, masks, and audio features once at init.

        For augment=True datasets, we still cache the base audio and text tokens,
        but apply random text masking at token level in __getitem__ instead of
        calling jieba + retokenise each time. This is faster and equivalent for the
        purpose of data augmentation (random token replacement with [MASK]).
        """
        print(f"[Dataset_sims] Pre-caching {len(self.texts)} samples "
              f"(augment={self.augment}) ...", flush=True)
        text_ids, text_masks, audio_vals, audio_masks = [], [], [], []
        for i in range(len(self.texts)):
            tok = self.tokenizer(
                self.texts[i].lower(), padding="max_length", truncation=True,
                max_length=self.max_length_text, add_special_tokens=True,
            )
            text_ids.append(tok["input_ids"])
            text_masks.append(tok["attention_mask"])
            wav = self._load_audio(self.video_ids[i], self.clip_ids[i])
            if self.augment:
                wav = augment_audio_sims(wav)
            feat = self.feature_extractor(
                wav, sampling_rate=16000,
                max_length=self.max_length_audio, truncation=True,
                padding="max_length", return_attention_mask=True,
            )
            audio_vals.append(feat["input_values"][0] if isinstance(feat["input_values"], list)
                               else np.array(feat["input_values"]).squeeze())
            audio_masks.append(feat["attention_mask"][0] if isinstance(feat["attention_mask"], list)
                                else np.array(feat["attention_mask"]).squeeze())
        self._cache = {
            "text_ids": np.array(text_ids, dtype=np.int64),
            "text_masks": np.array(text_masks, dtype=np.int64),
            "audio_vals": np.array(audio_vals, dtype=np.float32),
            "audio_masks": np.array(audio_masks, dtype=np.int64),
        }
        self._mask_token_id = int(self.tokenizer.mask_token_id or 103)
        print(f"[Dataset_sims] Cache built.", flush=True)

    def _load_audio(self, video_id, clip_id):
        path = os.path.join(
            self.audio_dir, video_id, f"{clip_id}.wav"
        )
        try:
            waveform, sr = torchaudio.load(path)
        except Exception:
            print(f"[WARNING] Corrupted audio, using silence: {path}")
            return torch.zeros(96000)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
        return waveform.squeeze()

    def __getitem__(self, index):
        ids = self._cache["text_ids"][index].copy()
        tmask = self._cache["text_masks"][index]
        if self.augment:
            real = (tmask == 1) & (ids != 101) & (ids != 102)
            mask_pos = real & (np.random.random(len(ids)) < 0.3)
            ids[mask_pos] = self._mask_token_id
        return {
            "text_tokens": torch.tensor(ids, dtype=torch.long),
            "text_masks": torch.tensor(tmask, dtype=torch.long),
            "audio_inputs": torch.tensor(self._cache["audio_vals"][index], dtype=torch.float32),
            "audio_masks": torch.tensor(self._cache["audio_masks"][index], dtype=torch.long),
            "targets": torch.tensor(self.targets_M[index], dtype=torch.float),
        }

    def __len__(self):
        return len(self.targets_M)

def data_loader(batch_size, dataset, seed=42, point_protocol='crane'):
    if dataset == 'mosi':
        csv_path = './data/MOSI/label.csv'
        audio_file_path = "./data/MOSI/wav"
        print(os.path.exists(csv_path))
        print(os.path.exists(audio_file_path))
        train_full = Dataset_mosi(csv_path, audio_file_path, 'train', augment = True)
        test_data = Dataset_mosi(csv_path, audio_file_path, 'test', augment = False)

        cal_data = Dataset_mosi(csv_path, audio_file_path, 'valid', augment = False)
        if point_protocol == 'sage':
            train_loader = DataLoader(train_full, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
            es_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
            cal_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
            return train_loader, test_loader, es_loader, cal_loader

        n_train_full = len(train_full)
        n_es = int(n_train_full * 0.077)
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        indices = torch.randperm(n_train_full, generator=generator)
        es_indices = indices[:n_es].tolist()
        train_indices = indices[n_es:].tolist()

        es_data = torch.utils.data.Subset(
            Dataset_mosi(csv_path, audio_file_path, 'train', augment=False),
            es_indices)
        train_data = torch.utils.data.Subset(train_full, train_indices)

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
        es_loader = DataLoader(es_data, batch_size=batch_size, shuffle=False)
        cal_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
        return train_loader, test_loader, es_loader, cal_loader
    elif dataset == 'mosei':
        csv_path = './data/MOSEI/label.csv'
        audio_file_path = "./data/MOSEI/wav"
        print(os.path.exists(csv_path))
        print(os.path.exists(audio_file_path))
        train_full = Dataset_mosi(csv_path, audio_file_path, 'train', augment=True)
        test_data = Dataset_mosi(csv_path, audio_file_path, 'test', augment=False)
        cal_data = Dataset_mosi(csv_path, audio_file_path, 'valid', augment=False)
        if point_protocol == 'sage':
            train_loader = DataLoader(train_full, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
            es_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
            cal_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
            return train_loader, test_loader, es_loader, cal_loader
        n_train_full = len(train_full)
        n_es = int(n_train_full * 0.077)
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        indices = torch.randperm(n_train_full, generator=generator)
        es_indices = indices[:n_es].tolist()
        train_indices = indices[n_es:].tolist()
        es_data = torch.utils.data.Subset(
            Dataset_mosi(csv_path, audio_file_path, 'train', augment=False),
            es_indices)
        train_data = torch.utils.data.Subset(train_full, train_indices)
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
        es_loader = DataLoader(es_data, batch_size=batch_size, shuffle=False)
        cal_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
        return train_loader, test_loader, es_loader, cal_loader
    elif dataset == 'sims':
        csv_path = './data/SIMS/label.csv'
        audio_file_path = "./data/SIMS/wav"
        print(os.path.exists(csv_path))
        print(os.path.exists(audio_file_path))
        train_full = Dataset_sims(csv_path, audio_file_path, 'train', augment=True)
        test_data = Dataset_sims(csv_path, audio_file_path, 'test', augment=False)
        cal_data = Dataset_sims(csv_path, audio_file_path, 'valid', augment=False)
        if point_protocol == 'sage':
            train_loader = DataLoader(train_full, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
            es_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
            cal_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
            return train_loader, test_loader, es_loader, cal_loader
        n_train_full = len(train_full)
        n_es = int(n_train_full * 0.077)
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        indices = torch.randperm(n_train_full, generator=generator)
        es_indices = indices[:n_es].tolist()
        train_indices = indices[n_es:].tolist()
        es_data = torch.utils.data.Subset(
            Dataset_sims(csv_path, audio_file_path, 'train', augment=False),
            es_indices)
        train_data = torch.utils.data.Subset(train_full, train_indices)
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
        es_loader = DataLoader(es_data, batch_size=batch_size, shuffle=False)
        cal_loader = DataLoader(cal_data, batch_size=batch_size, shuffle=False)
        return train_loader, test_loader, es_loader, cal_loader
    else:
        raise ValueError(f"Unsupported dataset: '{dataset}'. Supported: 'mosi', 'mosei', 'sims'.")
