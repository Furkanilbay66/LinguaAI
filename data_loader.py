# data_loader.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import json
import random

def create_word_data():
    """
    A1'den C1'e kadar İngilizce kelime veri seti oluşturur.
    Her kelimenin Türkçe anlamı da eklenir.
    """
    
    print("📚 İngilizce kelime veri seti oluşturuluyor...")
    
    # ============================================
    # A1 SEVİYE KELİMELER (Başlangıç)
    # ============================================
    a1_words = [
        # Sıfatlar
        {'en': 'big', 'tr': 'büyük', 'type': 'Sıfat'},
        {'en': 'small', 'tr': 'küçük', 'type': 'Sıfat'},
        {'en': 'good', 'tr': 'iyi', 'type': 'Sıfat'},
        {'en': 'bad', 'tr': 'kötü', 'type': 'Sıfat'},
        {'en': 'happy', 'tr': 'mutlu', 'type': 'Sıfat'},
        {'en': 'sad', 'tr': 'üzgün', 'type': 'Sıfat'},
        {'en': 'new', 'tr': 'yeni', 'type': 'Sıfat'},
        {'en': 'old', 'tr': 'eski', 'type': 'Sıfat'},
        {'en': 'young', 'tr': 'genç', 'type': 'Sıfat'},
        {'en': 'tall', 'tr': 'uzun (boy)', 'type': 'Sıfat'},
        {'en': 'short', 'tr': 'kısa', 'type': 'Sıfat'},
        {'en': 'long', 'tr': 'uzun', 'type': 'Sıfat'},
        {'en': 'high', 'tr': 'yüksek', 'type': 'Sıfat'},
        {'en': 'low', 'tr': 'düşük', 'type': 'Sıfat'},
        {'en': 'wide', 'tr': 'geniş', 'type': 'Sıfat'},
        {'en': 'narrow', 'tr': 'dar', 'type': 'Sıfat'},
        {'en': 'deep', 'tr': 'derin', 'type': 'Sıfat'},
        {'en': 'shallow', 'tr': 'sığ', 'type': 'Sıfat'},
        {'en': 'clean', 'tr': 'temiz', 'type': 'Sıfat'},
        {'en': 'dirty', 'tr': 'kirli', 'type': 'Sıfat'},
        {'en': 'easy', 'tr': 'kolay', 'type': 'Sıfat'},
        {'en': 'hard', 'tr': 'zor', 'type': 'Sıfat'},
        {'en': 'soft', 'tr': 'yumuşak', 'type': 'Sıfat'},
        {'en': 'heavy', 'tr': 'ağır', 'type': 'Sıfat'},
        {'en': 'light', 'tr': 'hafif', 'type': 'Sıfat'},
        {'en': 'fast', 'tr': 'hızlı', 'type': 'Sıfat'},
        {'en': 'slow', 'tr': 'yavaş', 'type': 'Sıfat'},
        {'en': 'hot', 'tr': 'sıcak', 'type': 'Sıfat'},
        {'en': 'cold', 'tr': 'soğuk', 'type': 'Sıfat'},
        {'en': 'warm', 'tr': 'ılık', 'type': 'Sıfat'},
        {'en': 'cool', 'tr': 'serin', 'type': 'Sıfat'},
        {'en': 'dry', 'tr': 'kuru', 'type': 'Sıfat'},
        {'en': 'wet', 'tr': 'ıslak', 'type': 'Sıfat'},
        {'en': 'sweet', 'tr': 'tatlı', 'type': 'Sıfat'},
        {'en': 'sour', 'tr': 'ekşi', 'type': 'Sıfat'},
        {'en': 'salty', 'tr': 'tuzlu', 'type': 'Sıfat'},
        {'en': 'bitter', 'tr': 'acı', 'type': 'Sıfat'},
        {'en': 'smooth', 'tr': 'pürüzsüz', 'type': 'Sıfat'},
        {'en': 'rough', 'tr': 'pürüzlü', 'type': 'Sıfat'},
        {'en': 'sharp', 'tr': 'keskin', 'type': 'Sıfat'},
        {'en': 'dull', 'tr': 'mat', 'type': 'Sıfat'},
        {'en': 'bright', 'tr': 'parlak', 'type': 'Sıfat'},
        {'en': 'dark', 'tr': 'karanlık', 'type': 'Sıfat'},
        {'en': 'loud', 'tr': 'yüksek sesli', 'type': 'Sıfat'},
        {'en': 'quiet', 'tr': 'sessiz', 'type': 'Sıfat'},
        {'en': 'full', 'tr': 'dolu', 'type': 'Sıfat'},
        {'en': 'empty', 'tr': 'boş', 'type': 'Sıfat'},
        {'en': 'open', 'tr': 'açık', 'type': 'Sıfat'},
        {'en': 'closed', 'tr': 'kapalı', 'type': 'Sıfat'},
        {'en': 'free', 'tr': 'özgür', 'type': 'Sıfat'},
        {'en': 'kind', 'tr': 'nazik', 'type': 'Sıfat'},
        {'en': 'polite', 'tr': 'kibar', 'type': 'Sıfat'},
        
        # Zarflar
        {'en': 'very', 'tr': 'çok', 'type': 'Zarf'},
        {'en': 'too', 'tr': 'fazla', 'type': 'Zarf'},
        {'en': 'so', 'tr': 'bu kadar', 'type': 'Zarf'},
        {'en': 'quite', 'tr': 'oldukça', 'type': 'Zarf'},
        {'en': 'pretty', 'tr': 'oldukça', 'type': 'Zarf'},
        {'en': 'really', 'tr': 'gerçekten', 'type': 'Zarf'},
        {'en': 'almost', 'tr': 'neredeyse', 'type': 'Zarf'},
        {'en': 'just', 'tr': 'sadece', 'type': 'Zarf'},
        {'en': 'only', 'tr': 'yalnızca', 'type': 'Zarf'},
        {'en': 'even', 'tr': 'hatta', 'type': 'Zarf'},
        {'en': 'well', 'tr': 'iyice', 'type': 'Zarf'},
        {'en': 'badly', 'tr': 'kötü bir şekilde', 'type': 'Zarf'},
        {'en': 'hard', 'tr': 'sıkıca', 'type': 'Zarf'},
        {'en': 'fast', 'tr': 'hızlıca', 'type': 'Zarf'},
        {'en': 'slowly', 'tr': 'yavaşça', 'type': 'Zarf'},
        {'en': 'quickly', 'tr': 'çabucak', 'type': 'Zarf'},
        {'en': 'carefully', 'tr': 'dikkatlice', 'type': 'Zarf'},
        {'en': 'loudly', 'tr': 'gürültülü bir şekilde', 'type': 'Zarf'},
        {'en': 'quietly', 'tr': 'sessizce', 'type': 'Zarf'},
        {'en': 'soon', 'tr': 'yakında', 'type': 'Zarf'},
        {'en': 'early', 'tr': 'erken', 'type': 'Zarf'},
        {'en': 'late', 'tr': 'geç', 'type': 'Zarf'},
        {'en': 'today', 'tr': 'bugün', 'type': 'Zarf'},
        {'en': 'yesterday', 'tr': 'dün', 'type': 'Zarf'},
        {'en': 'tomorrow', 'tr': 'yarın', 'type': 'Zarf'},
        {'en': 'now', 'tr': 'şimdi', 'type': 'Zarf'},
        {'en': 'then', 'tr': 'o zaman', 'type': 'Zarf'},
        {'en': 'always', 'tr': 'her zaman', 'type': 'Zarf'},
        {'en': 'never', 'tr': 'asla', 'type': 'Zarf'},
        {'en': 'sometimes', 'tr': 'bazen', 'type': 'Zarf'},
        {'en': 'often', 'tr': 'sık sık', 'type': 'Zarf'},
        {'en': 'usually', 'tr': 'genellikle', 'type': 'Zarf'},
        {'en': 'already', 'tr': 'zaten', 'type': 'Zarf'},
        {'en': 'yet', 'tr': 'henüz', 'type': 'Zarf'},
        {'en': 'still', 'tr': 'hala', 'type': 'Zarf'},
        {'en': 'ever', 'tr': 'hiç', 'type': 'Zarf'},
        {'en': 'also', 'tr': 'ayrıca', 'type': 'Zarf'},
        {'en': 'much', 'tr': 'çok', 'type': 'Zarf'},
        {'en': 'little', 'tr': 'az', 'type': 'Zarf'},
        {'en': 'enough', 'tr': 'yeterince', 'type': 'Zarf'},
        
        # Fiiller
        {'en': 'be', 'tr': 'olmak', 'type': 'Fiil'},
        {'en': 'have', 'tr': 'sahip olmak', 'type': 'Fiil'},
        {'en': 'do', 'tr': 'yapmak', 'type': 'Fiil'},
        {'en': 'make', 'tr': 'yapmak/üretmek', 'type': 'Fiil'},
        {'en': 'say', 'tr': 'söylemek', 'type': 'Fiil'},
        {'en': 'go', 'tr': 'gitmek', 'type': 'Fiil'},
        {'en': 'come', 'tr': 'gelmek', 'type': 'Fiil'},
        {'en': 'see', 'tr': 'görmek', 'type': 'Fiil'},
        {'en': 'get', 'tr': 'almak', 'type': 'Fiil'},
        {'en': 'take', 'tr': 'almak/götürmek', 'type': 'Fiil'},
        {'en': 'want', 'tr': 'istemek', 'type': 'Fiil'},
        {'en': 'need', 'tr': 'ihtiyaç duymak', 'type': 'Fiil'},
        {'en': 'know', 'tr': 'bilmek', 'type': 'Fiil'},
        {'en': 'think', 'tr': 'düşünmek', 'type': 'Fiil'},
        {'en': 'feel', 'tr': 'hissetmek', 'type': 'Fiil'},
        {'en': 'use', 'tr': 'kullanmak', 'type': 'Fiil'},
        {'en': 'like', 'tr': 'beğenmek/hoşlanmak', 'type': 'Fiil'},
        {'en': 'love', 'tr': 'sevmek', 'type': 'Fiil'},
        {'en': 'hate', 'tr': 'nefret etmek', 'type': 'Fiil'},
        {'en': 'can', 'tr': '-ebilmek', 'type': 'Fiil'},
        {'en': 'will', 'tr': '-ecek', 'type': 'Fiil'},
        {'en': 'must', 'tr': 'zorunda olmak', 'type': 'Fiil'},
        {'en': 'should', 'tr': '-meli', 'type': 'Fiil'},
        {'en': 'would', 'tr': '-erdi', 'type': 'Fiil'},
        {'en': 'could', 'tr': '-ebilirdi', 'type': 'Fiil'},
        {'en': 'may', 'tr': '-ebilir', 'type': 'Fiil'},
        {'en': 'might', 'tr': '-ebilir (olasılık)', 'type': 'Fiil'},
        {'en': 'try', 'tr': 'denemek', 'type': 'Fiil'},
        {'en': 'ask', 'tr': 'sormak/istemek', 'type': 'Fiil'},
        {'en': 'put', 'tr': 'koymak', 'type': 'Fiil'},
        {'en': 'call', 'tr': 'aramak/çağırmak', 'type': 'Fiil'},
        {'en': 'tell', 'tr': 'söylemek/anlatmak', 'type': 'Fiil'},
        {'en': 'show', 'tr': 'göstermek', 'type': 'Fiil'},
        {'en': 'keep', 'tr': 'tutmak/saklamak', 'type': 'Fiil'},
        {'en': 'leave', 'tr': 'bırakmak/ayrılmak', 'type': 'Fiil'},
        {'en': 'let', 'tr': 'izin vermek', 'type': 'Fiil'},
        {'en': 'start', 'tr': 'başlamak', 'type': 'Fiil'},
        {'en': 'stop', 'tr': 'durmak/durdurmak', 'type': 'Fiil'},
        {'en': 'work', 'tr': 'çalışmak', 'type': 'Fiil'},
        {'en': 'play', 'tr': 'oynamak', 'type': 'Fiil'},
        {'en': 'run', 'tr': 'koşmak', 'type': 'Fiil'},
        {'en': 'walk', 'tr': 'yürümek', 'type': 'Fiil'},
        {'en': 'talk', 'tr': 'konuşmak', 'type': 'Fiil'},
        {'en': 'listen', 'tr': 'dinlemek', 'type': 'Fiil'},
        {'en': 'read', 'tr': 'okumak', 'type': 'Fiil'},
        {'en': 'write', 'tr': 'yazmak', 'type': 'Fiil'},
        {'en': 'eat', 'tr': 'yemek', 'type': 'Fiil'},
        {'en': 'drink', 'tr': 'içmek', 'type': 'Fiil'},
        {'en': 'sleep', 'tr': 'uyumak', 'type': 'Fiil'},
    ]
    
    # ============================================
    # A2 SEVİYE KELİMELER (Temel)
    # ============================================
    a2_words = [
        {'en': 'beautiful', 'tr': 'güzel', 'type': 'Sıfat'},
        {'en': 'handsome', 'tr': 'yakışıklı', 'type': 'Sıfat'},
        {'en': 'ugly', 'tr': 'çirkin', 'type': 'Sıfat'},
        {'en': 'rude', 'tr': 'kaba', 'type': 'Sıfat'},
        {'en': 'clever', 'tr': 'zeki', 'type': 'Sıfat'},
        {'en': 'wise', 'tr': 'bilge', 'type': 'Sıfat'},
        {'en': 'brave', 'tr': 'cesur', 'type': 'Sıfat'},
        {'en': 'proud', 'tr': 'gururlu', 'type': 'Sıfat'},
        {'en': 'humble', 'tr': 'mütevazi', 'type': 'Sıfat'},
        {'en': 'generous', 'tr': 'cömert', 'type': 'Sıfat'},
        {'en': 'selfish', 'tr': 'bencil', 'type': 'Sıfat'},
        {'en': 'honest', 'tr': 'dürüst', 'type': 'Sıfat'},
        {'en': 'loyal', 'tr': 'sadık', 'type': 'Sıfat'},
        {'en': 'responsible', 'tr': 'sorumlu', 'type': 'Sıfat'},
        {'en': 'patient', 'tr': 'sabırlı', 'type': 'Sıfat'},
        {'en': 'impatient', 'tr': 'sabırsız', 'type': 'Sıfat'},
        {'en': 'sensitive', 'tr': 'hassas', 'type': 'Sıfat'},
        {'en': 'calm', 'tr': 'sakin', 'type': 'Sıfat'},
        {'en': 'nervous', 'tr': 'sinirli/gergin', 'type': 'Sıfat'},
        {'en': 'relaxed', 'tr': 'rahat', 'type': 'Sıfat'},
        {'en': 'pleased', 'tr': 'memnun', 'type': 'Sıfat'},
        {'en': 'angry', 'tr': 'kızgın', 'type': 'Sıfat'},
        {'en': 'worried', 'tr': 'endişeli', 'type': 'Sıfat'},
        {'en': 'excited', 'tr': 'heyecanlı', 'type': 'Sıfat'},
        {'en': 'afraid', 'tr': 'korkmuş', 'type': 'Sıfat'},
        {'en': 'surprised', 'tr': 'şaşırmış', 'type': 'Sıfat'},
        {'en': 'tired', 'tr': 'yorgun', 'type': 'Sıfat'},
        {'en': 'sleepy', 'tr': 'uykulu', 'type': 'Sıfat'},
        {'en': 'hungry', 'tr': 'aç', 'type': 'Sıfat'},
        {'en': 'thirsty', 'tr': 'susuz', 'type': 'Sıfat'},
        {'en': 'curious', 'tr': 'meraklı', 'type': 'Sıfat'},
        {'en': 'interested', 'tr': 'ilgili', 'type': 'Sıfat'},
        {'en': 'bored', 'tr': 'sıkılmış', 'type': 'Sıfat'},
        {'en': 'confused', 'tr': 'şaşkın', 'type': 'Sıfat'},
        {'en': 'embarrassed', 'tr': 'utanmış', 'type': 'Sıfat'},
        {'en': 'friendly', 'tr': 'arkadaşça', 'type': 'Sıfat'},
        {'en': 'helpful', 'tr': 'yardımsever', 'type': 'Sıfat'},
        {'en': 'important', 'tr': 'önemli', 'type': 'Sıfat'},
        {'en': 'beautifully', 'tr': 'güzelce', 'type': 'Zarf'},
        {'en': 'carefully', 'tr': 'dikkatlice', 'type': 'Zarf'},
        {'en': 'easily', 'tr': 'kolayca', 'type': 'Zarf'},
        {'en': 'freely', 'tr': 'özgürce', 'type': 'Zarf'},
        {'en': 'gently', 'tr': 'nazikçe', 'type': 'Zarf'},
        {'en': 'happily', 'tr': 'mutlulukla', 'type': 'Zarf'},
        {'en': 'honestly', 'tr': 'dürüstçe', 'type': 'Zarf'},
        {'en': 'kindly', 'tr': 'kibarca', 'type': 'Zarf'},
        {'en': 'neatly', 'tr': 'düzgünce', 'type': 'Zarf'},
        {'en': 'patiently', 'tr': 'sabırla', 'type': 'Zarf'},
        {'en': 'safely', 'tr': 'güvenle', 'type': 'Zarf'},
        {'en': 'smoothly', 'tr': 'pürüzsüzce', 'type': 'Zarf'},
        {'en': 'softly', 'tr': 'yumuşakça', 'type': 'Zarf'},
        {'en': 'strongly', 'tr': 'kuvvetle', 'type': 'Zarf'},
        {'en': 'suddenly', 'tr': 'aniden', 'type': 'Zarf'},
        {'en': 'sweetly', 'tr': 'tatlıca', 'type': 'Zarf'},
        {'en': 'tightly', 'tr': 'sıkıca', 'type': 'Zarf'},
        {'en': 'truly', 'tr': 'gerçekten', 'type': 'Zarf'},
        {'en': 'warmly', 'tr': 'sıcakça', 'type': 'Zarf'},
        {'en': 'weakly', 'tr': 'zayıfça', 'type': 'Zarf'},
        {'en': 'wisely', 'tr': 'bilgece', 'type': 'Zarf'},
        {'en': 'wrongly', 'tr': 'yanlışça', 'type': 'Zarf'},
        {'en': 'rarely', 'tr': 'nadiren', 'type': 'Zarf'},
        {'en': 'hardly', 'tr': 'neredeyse hiç', 'type': 'Zarf'},
        {'en': 'frequently', 'tr': 'sıkça', 'type': 'Zarf'},
        {'en': 'accept', 'tr': 'kabul etmek', 'type': 'Fiil'},
        {'en': 'achieve', 'tr': 'başarmak', 'type': 'Fiil'},
        {'en': 'admit', 'tr': 'itiraf etmek', 'type': 'Fiil'},
        {'en': 'advise', 'tr': 'tavsiye etmek', 'type': 'Fiil'},
        {'en': 'agree', 'tr': 'kabul etmek', 'type': 'Fiil'},
        {'en': 'allow', 'tr': 'izin vermek', 'type': 'Fiil'},
        {'en': 'apologize', 'tr': 'özür dilemek', 'type': 'Fiil'},
        {'en': 'appear', 'tr': 'görünmek', 'type': 'Fiil'},
        {'en': 'apply', 'tr': 'başvurmak', 'type': 'Fiil'},
        {'en': 'argue', 'tr': 'tartışmak', 'type': 'Fiil'},
        {'en': 'avoid', 'tr': 'kaçınmak', 'type': 'Fiil'},
        {'en': 'believe', 'tr': 'inanmak', 'type': 'Fiil'},
        {'en': 'blame', 'tr': 'suçlamak', 'type': 'Fiil'},
        {'en': 'borrow', 'tr': 'ödünç almak', 'type': 'Fiil'},
        {'en': 'breathe', 'tr': 'nefes almak', 'type': 'Fiil'},
        {'en': 'build', 'tr': 'inşa etmek', 'type': 'Fiil'},
        {'en': 'burn', 'tr': 'yanmak/yakmak', 'type': 'Fiil'},
        {'en': 'calculate', 'tr': 'hesaplamak', 'type': 'Fiil'},
        {'en': 'cancel', 'tr': 'iptal etmek', 'type': 'Fiil'},
        {'en': 'capture', 'tr': 'yakalamak', 'type': 'Fiil'},
        {'en': 'celebrate', 'tr': 'kutlamak', 'type': 'Fiil'},
        {'en': 'change', 'tr': 'değişmek', 'type': 'Fiil'},
        {'en': 'choose', 'tr': 'seçmek', 'type': 'Fiil'},
        {'en': 'claim', 'tr': 'iddia etmek', 'type': 'Fiil'},
        {'en': 'collect', 'tr': 'toplamak', 'type': 'Fiil'},
        {'en': 'compare', 'tr': 'karşılaştırmak', 'type': 'Fiil'},
        {'en': 'compete', 'tr': 'yarışmak', 'type': 'Fiil'},
        {'en': 'complain', 'tr': 'şikayet etmek', 'type': 'Fiil'},
        {'en': 'complete', 'tr': 'tamamlamak', 'type': 'Fiil'},
        {'en': 'confuse', 'tr': 'şaşırtmak', 'type': 'Fiil'},
        {'en': 'connect', 'tr': 'bağlamak', 'type': 'Fiil'},
        {'en': 'consider', 'tr': 'değerlendirmek', 'type': 'Fiil'},
        {'en': 'continue', 'tr': 'devam etmek', 'type': 'Fiil'},
        {'en': 'control', 'tr': 'kontrol etmek', 'type': 'Fiil'},
        {'en': 'convince', 'tr': 'ikna etmek', 'type': 'Fiil'},
    ]
    
    # ============================================
    # B1 SEVİYE KELİMELER (Orta)
    # ============================================
    b1_words = [
        {'en': 'ambitious', 'tr': 'hırslı', 'type': 'Sıfat'},
        {'en': 'aggressive', 'tr': 'saldırgan', 'type': 'Sıfat'},
        {'en': 'anxious', 'tr': 'endişeli', 'type': 'Sıfat'},
        {'en': 'arrogant', 'tr': 'kibirli', 'type': 'Sıfat'},
        {'en': 'assertive', 'tr': 'iddialı', 'type': 'Sıfat'},
        {'en': 'cautious', 'tr': 'temkinli', 'type': 'Sıfat'},
        {'en': 'confident', 'tr': 'kendinden emin', 'type': 'Sıfat'},
        {'en': 'considerate', 'tr': 'düşünceli', 'type': 'Sıfat'},
        {'en': 'creative', 'tr': 'yaratıcı', 'type': 'Sıfat'},
        {'en': 'critical', 'tr': 'eleştirel', 'type': 'Sıfat'},
        {'en': 'decisive', 'tr': 'kararlı', 'type': 'Sıfat'},
        {'en': 'determined', 'tr': 'kararlı', 'type': 'Sıfat'},
        {'en': 'eager', 'tr': 'istekli', 'type': 'Sıfat'},
        {'en': 'efficient', 'tr': 'verimli', 'type': 'Sıfat'},
        {'en': 'enthusiastic', 'tr': 'hevesli', 'type': 'Sıfat'},
        {'en': 'flexible', 'tr': 'esnek', 'type': 'Sıfat'},
        {'en': 'frustrated', 'tr': 'hayal kırıklığına uğramış', 'type': 'Sıfat'},
        {'en': 'insecure', 'tr': 'güvensiz', 'type': 'Sıfat'},
        {'en': 'intelligent', 'tr': 'zeki', 'type': 'Sıfat'},
        {'en': 'independent', 'tr': 'bağımsız', 'type': 'Sıfat'},
        {'en': 'jealous', 'tr': 'kıskanç', 'type': 'Sıfat'},
        {'en': 'lazy', 'tr': 'tembel', 'type': 'Sıfat'},
        {'en': 'logical', 'tr': 'mantıklı', 'type': 'Sıfat'},
        {'en': 'mature', 'tr': 'olgun', 'type': 'Sıfat'},
        {'en': 'modest', 'tr': 'mütevazi', 'type': 'Sıfat'},
        {'en': 'naive', 'tr': 'saf', 'type': 'Sıfat'},
        {'en': 'objective', 'tr': 'nesnel', 'type': 'Sıfat'},
        {'en': 'optimistic', 'tr': 'iyimser', 'type': 'Sıfat'},
        {'en': 'pessimistic', 'tr': 'kötümser', 'type': 'Sıfat'},
        {'en': 'practical', 'tr': 'pratik', 'type': 'Sıfat'},
        {'en': 'reliable', 'tr': 'güvenilir', 'type': 'Sıfat'},
        {'en': 'resourceful', 'tr': 'becerikli', 'type': 'Sıfat'},
        {'en': 'sensible', 'tr': 'makul', 'type': 'Sıfat'},
        {'en': 'sincere', 'tr': 'içten', 'type': 'Sıfat'},
        {'en': 'stubborn', 'tr': 'inatçı', 'type': 'Sıfat'},
        {'en': 'tolerant', 'tr': 'hoşgörülü', 'type': 'Sıfat'},
        {'en': 'trustworthy', 'tr': 'güvenilir', 'type': 'Sıfat'},
        {'en': 'versatile', 'tr': 'çok yönlü', 'type': 'Sıfat'},
        {'en': 'vulnerable', 'tr': 'kırılgan', 'type': 'Sıfat'},
        {'en': 'well-behaved', 'tr': 'terbiyeli', 'type': 'Sıfat'},
        {'en': 'well-known', 'tr': 'ünlü', 'type': 'Sıfat'},
        {'en': 'wise', 'tr': 'bilge', 'type': 'Sıfat'},
        {'en': 'witty', 'tr': 'nükteli', 'type': 'Sıfat'},
        {'en': 'actually', 'tr': 'aslında', 'type': 'Zarf'},
        {'en': 'basically', 'tr': 'temelde', 'type': 'Zarf'},
        {'en': 'certainly', 'tr': 'kesinlikle', 'type': 'Zarf'},
        {'en': 'clearly', 'tr': 'açıkça', 'type': 'Zarf'},
        {'en': 'completely', 'tr': 'tamamen', 'type': 'Zarf'},
        {'en': 'constantly', 'tr': 'sürekli', 'type': 'Zarf'},
        {'en': 'deliberately', 'tr': 'kasıtlı olarak', 'type': 'Zarf'},
        {'en': 'directly', 'tr': 'doğrudan', 'type': 'Zarf'},
        {'en': 'effectively', 'tr': 'etkili bir şekilde', 'type': 'Zarf'},
        {'en': 'entirely', 'tr': 'tamamen', 'type': 'Zarf'},
        {'en': 'especially', 'tr': 'özellikle', 'type': 'Zarf'},
        {'en': 'eventually', 'tr': 'sonunda', 'type': 'Zarf'},
        {'en': 'exactly', 'tr': 'tam olarak', 'type': 'Zarf'},
        {'en': 'extremely', 'tr': 'aşırı derecede', 'type': 'Zarf'},
        {'en': 'finally', 'tr': 'son olarak', 'type': 'Zarf'},
        {'en': 'generally', 'tr': 'genellikle', 'type': 'Zarf'},
        {'en': 'gradually', 'tr': 'yavaş yavaş', 'type': 'Zarf'},
        {'en': 'immediately', 'tr': 'hemen', 'type': 'Zarf'},
        {'en': 'increasingly', 'tr': 'giderek', 'type': 'Zarf'},
        {'en': 'initially', 'tr': 'başlangıçta', 'type': 'Zarf'},
        {'en': 'largely', 'tr': 'büyük ölçüde', 'type': 'Zarf'},
        {'en': 'mainly', 'tr': 'çoğunlukla', 'type': 'Zarf'},
        {'en': 'naturally', 'tr': 'doğal olarak', 'type': 'Zarf'},
        {'en': 'necessarily', 'tr': 'zorunlu olarak', 'type': 'Zarf'},
        {'en': 'normally', 'tr': 'normalde', 'type': 'Zarf'},
        {'en': 'obviously', 'tr': 'açıkçası', 'type': 'Zarf'},
        {'en': 'occasionally', 'tr': 'ara sıra', 'type': 'Zarf'},
        {'en': 'particularly', 'tr': 'özellikle', 'type': 'Zarf'},
        {'en': 'perfectly', 'tr': 'mükemmel bir şekilde', 'type': 'Zarf'},
        {'en': 'possibly', 'tr': 'muhtemelen', 'type': 'Zarf'},
        {'en': 'precisely', 'tr': 'tam olarak', 'type': 'Zarf'},
        {'en': 'primarily', 'tr': 'öncelikle', 'type': 'Zarf'},
        {'en': 'probably', 'tr': 'muhtemelen', 'type': 'Zarf'},
        {'en': 'properly', 'tr': 'düzgün bir şekilde', 'type': 'Zarf'},
        {'en': 'reasonably', 'tr': 'makul bir şekilde', 'type': 'Zarf'},
        {'en': 'regularly', 'tr': 'düzenli olarak', 'type': 'Zarf'},
        {'en': 'relatively', 'tr': 'nispeten', 'type': 'Zarf'},
        {'en': 'repeatedly', 'tr': 'tekrar tekrar', 'type': 'Zarf'},
        {'en': 'simply', 'tr': 'basitçe', 'type': 'Zarf'},
        {'en': 'slightly', 'tr': 'biraz', 'type': 'Zarf'},
        {'en': 'specifically', 'tr': 'özellikle', 'type': 'Zarf'},
        {'en': 'strongly', 'tr': 'kuvvetle', 'type': 'Zarf'},
        {'en': 'suddenly', 'tr': 'aniden', 'type': 'Zarf'},
        {'en': 'totally', 'tr': 'tamamen', 'type': 'Zarf'},
        {'en': 'ultimately', 'tr': 'sonuç olarak', 'type': 'Zarf'},
        {'en': 'abandon', 'tr': 'terk etmek', 'type': 'Fiil'},
        {'en': 'absorb', 'tr': 'emmek/özümsemek', 'type': 'Fiil'},
        {'en': 'accelerate', 'tr': 'hızlandırmak', 'type': 'Fiil'},
        {'en': 'accommodate', 'tr': 'barındırmak', 'type': 'Fiil'},
        {'en': 'accompany', 'tr': 'eşlik etmek', 'type': 'Fiil'},
        {'en': 'accomplish', 'tr': 'başarmak', 'type': 'Fiil'},
        {'en': 'accumulate', 'tr': 'biriktirmek', 'type': 'Fiil'},
        {'en': 'acknowledge', 'tr': 'kabul etmek', 'type': 'Fiil'},
        {'en': 'acquire', 'tr': 'edinmek', 'type': 'Fiil'},
        {'en': 'adapt', 'tr': 'uyarlamak', 'type': 'Fiil'},
        {'en': 'adjust', 'tr': 'ayarlamak', 'type': 'Fiil'},
        {'en': 'administer', 'tr': 'yönetmek', 'type': 'Fiil'},
        {'en': 'adopt', 'tr': 'benimsemek', 'type': 'Fiil'},
        {'en': 'advance', 'tr': 'ilerlemek', 'type': 'Fiil'},
        {'en': 'advertise', 'tr': 'reklam yapmak', 'type': 'Fiil'},
        {'en': 'affect', 'tr': 'etkilemek', 'type': 'Fiil'},
        {'en': 'allocate', 'tr': 'tahsis etmek', 'type': 'Fiil'},
        {'en': 'alter', 'tr': 'değiştirmek', 'type': 'Fiil'},
        {'en': 'amplify', 'tr': 'güçlendirmek', 'type': 'Fiil'},
        {'en': 'analyze', 'tr': 'analiz etmek', 'type': 'Fiil'},
        {'en': 'announce', 'tr': 'duyurmak', 'type': 'Fiil'},
        {'en': 'anticipate', 'tr': 'tahmin etmek', 'type': 'Fiil'},
        {'en': 'appreciate', 'tr': 'takdir etmek', 'type': 'Fiil'},
        {'en': 'approach', 'tr': 'yaklaşmak', 'type': 'Fiil'},
        {'en': 'assemble', 'tr': 'toplamak', 'type': 'Fiil'},
        {'en': 'assess', 'tr': 'değerlendirmek', 'type': 'Fiil'},
        {'en': 'assign', 'tr': 'atamak', 'type': 'Fiil'},
        {'en': 'assist', 'tr': 'yardım etmek', 'type': 'Fiil'},
        {'en': 'assume', 'tr': 'varsaymak', 'type': 'Fiil'},
        {'en': 'attain', 'tr': 'ulaşmak', 'type': 'Fiil'},
        {'en': 'attempt', 'tr': 'girişmek', 'type': 'Fiil'},
        {'en': 'attract', 'tr': 'çekmek', 'type': 'Fiil'},
        {'en': 'authorize', 'tr': 'yetkilendirmek', 'type': 'Fiil'},
    ]
    
    # ============================================
    # B2 SEVİYE KELİMELER (Orta-İleri)
    # ============================================
    b2_words = [
        {'en': 'accommodating', 'tr': 'uyumlu', 'type': 'Sıfat'},
        {'en': 'accountable', 'tr': 'sorumlu', 'type': 'Sıfat'},
        {'en': 'accustomed', 'tr': 'alışkın', 'type': 'Sıfat'},
        {'en': 'adequate', 'tr': 'yeterli', 'type': 'Sıfat'},
        {'en': 'alternative', 'tr': 'alternatif', 'type': 'Sıfat'},
        {'en': 'apparent', 'tr': 'belirgin', 'type': 'Sıfat'},
        {'en': 'arbitrary', 'tr': 'keyfi', 'type': 'Sıfat'},
        {'en': 'artificial', 'tr': 'yapay', 'type': 'Sıfat'},
        {'en': 'audible', 'tr': 'işitilebilir', 'type': 'Sıfat'},
        {'en': 'authentic', 'tr': 'özgün', 'type': 'Sıfat'},
        {'en': 'beneficial', 'tr': 'faydalı', 'type': 'Sıfat'},
        {'en': 'capable', 'tr': 'yetenekli', 'type': 'Sıfat'},
        {'en': 'characteristic', 'tr': 'karakteristik', 'type': 'Sıfat'},
        {'en': 'coherent', 'tr': 'tutarlı', 'type': 'Sıfat'},
        {'en': 'collective', 'tr': 'kolektif', 'type': 'Sıfat'},
        {'en': 'compatible', 'tr': 'uyumlu', 'type': 'Sıfat'},
        {'en': 'competitive', 'tr': 'rekabetçi', 'type': 'Sıfat'},
        {'en': 'comprehensive', 'tr': 'kapsamlı', 'type': 'Sıfat'},
        {'en': 'conscious', 'tr': 'bilinçli', 'type': 'Sıfat'},
        {'en': 'consecutive', 'tr': 'ardışık', 'type': 'Sıfat'},
        {'en': 'considerable', 'tr': 'önemli', 'type': 'Sıfat'},
        {'en': 'consistent', 'tr': 'tutarlı', 'type': 'Sıfat'},
        {'en': 'controversial', 'tr': 'tartışmalı', 'type': 'Sıfat'},
        {'en': 'conventional', 'tr': 'geleneksel', 'type': 'Sıfat'},
        {'en': 'convincing', 'tr': 'ikna edici', 'type': 'Sıfat'},
        {'en': 'cumulative', 'tr': 'kümülatif', 'type': 'Sıfat'},
        {'en': 'decisive', 'tr': 'kesin', 'type': 'Sıfat'},
        {'en': 'definite', 'tr': 'kesin', 'type': 'Sıfat'},
        {'en': 'delicate', 'tr': 'hassas', 'type': 'Sıfat'},
        {'en': 'determined', 'tr': 'kararlı', 'type': 'Sıfat'},
        {'en': 'diplomatic', 'tr': 'diplomatik', 'type': 'Sıfat'},
        {'en': 'distinct', 'tr': 'belirgin', 'type': 'Sıfat'},
        {'en': 'diverse', 'tr': 'çeşitli', 'type': 'Sıfat'},
        {'en': 'dominant', 'tr': 'baskın', 'type': 'Sıfat'},
        {'en': 'dramatic', 'tr': 'dramatik', 'type': 'Sıfat'},
        {'en': 'dynamic', 'tr': 'dinamik', 'type': 'Sıfat'},
        {'en': 'efficient', 'tr': 'verimli', 'type': 'Sıfat'},
        {'en': 'elaborate', 'tr': 'ayrıntılı', 'type': 'Sıfat'},
        {'en': 'accordingly', 'tr': 'buna göre', 'type': 'Zarf'},
        {'en': 'adequately', 'tr': 'yeterince', 'type': 'Zarf'},
        {'en': 'adversely', 'tr': 'olumsuz bir şekilde', 'type': 'Zarf'},
        {'en': 'apparently', 'tr': 'görünüşe göre', 'type': 'Zarf'},
        {'en': 'approximately', 'tr': 'yaklaşık olarak', 'type': 'Zarf'},
        {'en': 'automatically', 'tr': 'otomatik olarak', 'type': 'Zarf'},
        {'en': 'briefly', 'tr': 'kısaca', 'type': 'Zarf'},
        {'en': 'casually', 'tr': 'rahatça', 'type': 'Zarf'},
        {'en': 'cautiously', 'tr': 'temkinli bir şekilde', 'type': 'Zarf'},
        {'en': 'closely', 'tr': 'yakından', 'type': 'Zarf'},
        {'en': 'commonly', 'tr': 'yaygın olarak', 'type': 'Zarf'},
        {'en': 'consciously', 'tr': 'bilinçli olarak', 'type': 'Zarf'},
        {'en': 'consequently', 'tr': 'sonuç olarak', 'type': 'Zarf'},
        {'en': 'continuously', 'tr': 'sürekli olarak', 'type': 'Zarf'},
        {'en': 'conversely', 'tr': 'aksine', 'type': 'Zarf'},
        {'en': 'critically', 'tr': 'eleştirel bir şekilde', 'type': 'Zarf'},
        {'en': 'cunningly', 'tr': 'kurnazca', 'type': 'Zarf'},
        {'en': 'curiously', 'tr': 'merakla', 'type': 'Zarf'},
        {'en': 'desperately', 'tr': 'umutsuzca', 'type': 'Zarf'},
        {'en': 'differently', 'tr': 'farklı bir şekilde', 'type': 'Zarf'},
        {'en': 'elsewhere', 'tr': 'başka bir yerde', 'type': 'Zarf'},
        {'en': 'enormously', 'tr': 'muazzam bir şekilde', 'type': 'Zarf'},
        {'en': 'accompany', 'tr': 'eşlik etmek', 'type': 'Fiil'},
        {'en': 'accumulate', 'tr': 'biriktirmek', 'type': 'Fiil'},
        {'en': 'acquire', 'tr': 'edinmek', 'type': 'Fiil'},
        {'en': 'adapt', 'tr': 'uyarlamak', 'type': 'Fiil'},
        {'en': 'adjust', 'tr': 'ayarlamak', 'type': 'Fiil'},
        {'en': 'administer', 'tr': 'yönetmek', 'type': 'Fiil'},
        {'en': 'advocate', 'tr': 'savunmak', 'type': 'Fiil'},
        {'en': 'affect', 'tr': 'etkilemek', 'type': 'Fiil'},
        {'en': 'aggregate', 'tr': 'toplamak', 'type': 'Fiil'},
        {'en': 'alienate', 'tr': 'yabancılaştırmak', 'type': 'Fiil'},
        {'en': 'allocate', 'tr': 'tahsis etmek', 'type': 'Fiil'},
        {'en': 'amend', 'tr': 'düzeltmek', 'type': 'Fiil'},
        {'en': 'appraise', 'tr': 'değerlendirmek', 'type': 'Fiil'},
        {'en': 'ascertain', 'tr': 'belirlemek', 'type': 'Fiil'},
        {'en': 'assess', 'tr': 'değerlendirmek', 'type': 'Fiil'},
        {'en': 'assume', 'tr': 'varsaymak', 'type': 'Fiil'},
        {'en': 'attain', 'tr': 'ulaşmak', 'type': 'Fiil'},
        {'en': 'authorize', 'tr': 'yetkilendirmek', 'type': 'Fiil'},
        {'en': 'balance', 'tr': 'dengelemek', 'type': 'Fiil'},
        {'en': 'bargain', 'tr': 'pazarlık etmek', 'type': 'Fiil'},
        {'en': 'benefit', 'tr': 'yararlanmak', 'type': 'Fiil'},
        {'en': 'brief', 'tr': 'özetlemek', 'type': 'Fiil'},
        {'en': 'broaden', 'tr': 'genişletmek', 'type': 'Fiil'},
        {'en': 'capture', 'tr': 'yakalamak', 'type': 'Fiil'},
        {'en': 'categorize', 'tr': 'kategorize etmek', 'type': 'Fiil'},
        {'en': 'clarify', 'tr': 'açıklığa kavuşturmak', 'type': 'Fiil'},
        {'en': 'coincide', 'tr': 'çakışmak', 'type': 'Fiil'},
        {'en': 'collapse', 'tr': 'çökmek', 'type': 'Fiil'},
        {'en': 'comment', 'tr': 'yorum yapmak', 'type': 'Fiil'},
        {'en': 'commute', 'tr': 'gidip gelmek', 'type': 'Fiil'},
        {'en': 'compile', 'tr': 'derlemek', 'type': 'Fiil'},
        {'en': 'conceive', 'tr': 'tasarlamak', 'type': 'Fiil'},
        {'en': 'concentrate', 'tr': 'konsantre olmak', 'type': 'Fiil'},
        {'en': 'conclude', 'tr': 'sonuçlandırmak', 'type': 'Fiil'},
        {'en': 'conduct', 'tr': 'yürütmek', 'type': 'Fiil'},
    ]
    
    # ============================================
    # C1 SEVİYE KELİMELER (İleri)
    # ============================================
    c1_words = [
        {'en': 'abbreviated', 'tr': 'kısaltılmış', 'type': 'Sıfat'},
        {'en': 'abstract', 'tr': 'soyut', 'type': 'Sıfat'},
        {'en': 'academic', 'tr': 'akademik', 'type': 'Sıfat'},
        {'en': 'accessible', 'tr': 'erişilebilir', 'type': 'Sıfat'},
        {'en': 'acclaimed', 'tr': 'beğenilmiş', 'type': 'Sıfat'},
        {'en': 'accomplished', 'tr': 'başarılı', 'type': 'Sıfat'},
        {'en': 'accountable', 'tr': 'sorumlu', 'type': 'Sıfat'},
        {'en': 'adaptive', 'tr': 'uyarlanabilir', 'type': 'Sıfat'},
        {'en': 'adept', 'tr': 'usta', 'type': 'Sıfat'},
        {'en': 'adverse', 'tr': 'olumsuz', 'type': 'Sıfat'},
        {'en': 'aesthetic', 'tr': 'estetik', 'type': 'Sıfat'},
        {'en': 'affluent', 'tr': 'varlıklı', 'type': 'Sıfat'},
        {'en': 'ambiguous', 'tr': 'belirsiz', 'type': 'Sıfat'},
        {'en': 'analogous', 'tr': 'benzer', 'type': 'Sıfat'},
        {'en': 'apprehensive', 'tr': 'kaygılı', 'type': 'Sıfat'},
        {'en': 'articulate', 'tr': 'düzgün konuşan', 'type': 'Sıfat'},
        {'en': 'authenticated', 'tr': 'doğrulanmış', 'type': 'Sıfat'},
        {'en': 'autonomous', 'tr': 'özerk', 'type': 'Sıfat'},
        {'en': 'benevolent', 'tr': 'hayırsever', 'type': 'Sıfat'},
        {'en': 'charismatic', 'tr': 'karizmatik', 'type': 'Sıfat'},
        {'en': 'coherent', 'tr': 'tutarlı', 'type': 'Sıfat'},
        {'en': 'collaborative', 'tr': 'işbirlikçi', 'type': 'Sıfat'},
        {'en': 'compassionate', 'tr': 'şefkatli', 'type': 'Sıfat'},
        {'en': 'compatible', 'tr': 'uyumlu', 'type': 'Sıfat'},
        {'en': 'competent', 'tr': 'yetenekli', 'type': 'Sıfat'},
        {'en': 'complacent', 'tr': 'kayıtsız', 'type': 'Sıfat'},
        {'en': 'comprehensive', 'tr': 'kapsamlı', 'type': 'Sıfat'},
        {'en': 'compulsory', 'tr': 'zorunlu', 'type': 'Sıfat'},
        {'en': 'conceivable', 'tr': 'düşünülebilir', 'type': 'Sıfat'},
        {'en': 'confidential', 'tr': 'gizli', 'type': 'Sıfat'},
        {'en': 'conservative', 'tr': 'muhafazakar', 'type': 'Sıfat'},
        {'en': 'consistent', 'tr': 'tutarlı', 'type': 'Sıfat'},
        {'en': 'accordingly', 'tr': 'buna göre', 'type': 'Zarf'},
        {'en': 'accountably', 'tr': 'sorumlu bir şekilde', 'type': 'Zarf'},
        {'en': 'adaptively', 'tr': 'uyarlanabilir şekilde', 'type': 'Zarf'},
        {'en': 'adequately', 'tr': 'yeterince', 'type': 'Zarf'},
        {'en': 'adversely', 'tr': 'olumsuz şekilde', 'type': 'Zarf'},
        {'en': 'aesthetically', 'tr': 'estetik açıdan', 'type': 'Zarf'},
        {'en': 'allegedly', 'tr': 'iddiaya göre', 'type': 'Zarf'},
        {'en': 'alternatively', 'tr': 'alternatif olarak', 'type': 'Zarf'},
        {'en': 'ambiguously', 'tr': 'belirsiz bir şekilde', 'type': 'Zarf'},
        {'en': 'analogously', 'tr': 'benzer şekilde', 'type': 'Zarf'},
        {'en': 'apparently', 'tr': 'görünüşe göre', 'type': 'Zarf'},
        {'en': 'appropriately', 'tr': 'uygun bir şekilde', 'type': 'Zarf'},
        {'en': 'approximately', 'tr': 'yaklaşık olarak', 'type': 'Zarf'},
        {'en': 'authoritatively', 'tr': 'otoriter bir şekilde', 'type': 'Zarf'},
        {'en': 'authentically', 'tr': 'özgün bir şekilde', 'type': 'Zarf'},
        {'en': 'automatically', 'tr': 'otomatik olarak', 'type': 'Zarf'},
        {'en': 'beneficially', 'tr': 'faydalı bir şekilde', 'type': 'Zarf'},
        {'en': 'broadly', 'tr': 'geniş çapta', 'type': 'Zarf'},
        {'en': 'chronologically', 'tr': 'kronolojik olarak', 'type': 'Zarf'},
        {'en': 'circumstantially', 'tr': 'dolaylı olarak', 'type': 'Zarf'},
        {'en': 'coherently', 'tr': 'tutarlı bir şekilde', 'type': 'Zarf'},
        {'en': 'collaboratively', 'tr': 'işbirliği içinde', 'type': 'Zarf'},
        {'en': 'collectively', 'tr': 'kolektif olarak', 'type': 'Zarf'},
        {'en': 'competently', 'tr': 'yeterli bir şekilde', 'type': 'Zarf'},
        {'en': 'comprehensively', 'tr': 'kapsamlı bir şekilde', 'type': 'Zarf'},
        {'en': 'conclusively', 'tr': 'kesin olarak', 'type': 'Zarf'},
        {'en': 'concurrently', 'tr': 'eş zamanlı olarak', 'type': 'Zarf'},
        {'en': 'confidently', 'tr': 'kendinden emin bir şekilde', 'type': 'Zarf'},
        {'en': 'consecutively', 'tr': 'ardışık olarak', 'type': 'Zarf'},
        {'en': 'consistently', 'tr': 'tutarlı bir şekilde', 'type': 'Zarf'},
        {'en': 'conspicuously', 'tr': 'göze çarpan bir şekilde', 'type': 'Zarf'},
        {'en': 'constructively', 'tr': 'yapıcı bir şekilde', 'type': 'Zarf'},
        {'en': 'contemporarily', 'tr': 'çağdaş olarak', 'type': 'Zarf'},
        {'en': 'continuously', 'tr': 'sürekli olarak', 'type': 'Zarf'},
        {'en': 'abbreviate', 'tr': 'kısaltmak', 'type': 'Fiil'},
        {'en': 'absorb', 'tr': 'emmek', 'type': 'Fiil'},
        {'en': 'accelerate', 'tr': 'hızlandırmak', 'type': 'Fiil'},
        {'en': 'accommodate', 'tr': 'barındırmak', 'type': 'Fiil'},
        {'en': 'accompany', 'tr': 'eşlik etmek', 'type': 'Fiil'},
        {'en': 'accomplish', 'tr': 'başarmak', 'type': 'Fiil'},
        {'en': 'accumulate', 'tr': 'biriktirmek', 'type': 'Fiil'},
        {'en': 'acknowledge', 'tr': 'kabul etmek', 'type': 'Fiil'},
        {'en': 'acquire', 'tr': 'edinmek', 'type': 'Fiil'},
        {'en': 'adapt', 'tr': 'uyarlamak', 'type': 'Fiil'},
        {'en': 'adjust', 'tr': 'ayarlamak', 'type': 'Fiil'},
        {'en': 'administer', 'tr': 'yönetmek', 'type': 'Fiil'},
        {'en': 'adopt', 'tr': 'benimsemek', 'type': 'Fiil'},
        {'en': 'advance', 'tr': 'ilerlemek', 'type': 'Fiil'},
        {'en': 'advertise', 'tr': 'reklam yapmak', 'type': 'Fiil'},
        {'en': 'affect', 'tr': 'etkilemek', 'type': 'Fiil'},
        {'en': 'allocate', 'tr': 'tahsis etmek', 'type': 'Fiil'},
        {'en': 'alter', 'tr': 'değiştirmek', 'type': 'Fiil'},
        {'en': 'amplify', 'tr': 'güçlendirmek', 'type': 'Fiil'},
        {'en': 'analyze', 'tr': 'analiz etmek', 'type': 'Fiil'},
        {'en': 'announce', 'tr': 'duyurmak', 'type': 'Fiil'},
        {'en': 'anticipate', 'tr': 'tahmin etmek', 'type': 'Fiil'},
        {'en': 'appreciate', 'tr': 'takdir etmek', 'type': 'Fiil'},
        {'en': 'approach', 'tr': 'yaklaşmak', 'type': 'Fiil'},
        {'en': 'assemble', 'tr': 'toplamak', 'type': 'Fiil'},
        {'en': 'assess', 'tr': 'değerlendirmek', 'type': 'Fiil'},
        {'en': 'assign', 'tr': 'atamak', 'type': 'Fiil'},
        {'en': 'assist', 'tr': 'yardım etmek', 'type': 'Fiil'},
        {'en': 'assume', 'tr': 'varsaymak', 'type': 'Fiil'},
        {'en': 'attain', 'tr': 'ulaşmak', 'type': 'Fiil'},
        {'en': 'attempt', 'tr': 'girişmek', 'type': 'Fiil'},
        {'en': 'attract', 'tr': 'çekmek', 'type': 'Fiil'},
        {'en': 'authorize', 'tr': 'yetkilendirmek', 'type': 'Fiil'},
        {'en': 'balance', 'tr': 'dengelemek', 'type': 'Fiil'},
        {'en': 'bargain', 'tr': 'pazarlık etmek', 'type': 'Fiil'},
        {'en': 'benefit', 'tr': 'yararlanmak', 'type': 'Fiil'},
        {'en': 'broaden', 'tr': 'genişletmek', 'type': 'Fiil'},
    ]
    
    # Tüm kelimeleri birleştir
    all_words = a1_words + a2_words + b1_words + b2_words + c1_words
    
    # Veriyi DataFrame'e dönüştür
    data = []
    levels = {'A1': 0, 'A2': 1, 'B1': 2, 'B2': 3, 'C1': 4}
    
    # Her kelime için seviyesini belirle
    for word in all_words:
        if word in a1_words:
            level = 'A1'
        elif word in a2_words:
            level = 'A2'
        elif word in b1_words:
            level = 'B1'
        elif word in b2_words:
            level = 'B2'
        else:
            level = 'C1'
        
        data.append({
            'kelime': word['en'],
            'turkce': word['tr'],
            'tur': word['type'],
            'seviye': level,
            'seviye_kod': levels[level],
            'uzunluk': len(word['en']),
            'hece_sayisi': len(word['en']) // 3 + 1
        })
    
    df = pd.DataFrame(data)
    
    print(f"✅ {len(df)} kelime oluşturuldu!")
    print(f"   Seviye dağılımı:")
    print(df['seviye'].value_counts().sort_index())
    print(f"\n   Tür dağılımı:")
    print(df['tur'].value_counts())
    
    # Türkçe anlamları JSON olarak kaydet
    os.makedirs('data', exist_ok=True)
    with open('data/words_with_tr.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    return df

def prepare_data(df):
    """Veriyi model için hazırlar"""
    
    # Label Encoding
    le_word = LabelEncoder()
    le_type = LabelEncoder()
    le_level = LabelEncoder()
    
    df['kelime_encoded'] = le_word.fit_transform(df['kelime'])
    df['tur_encoded'] = le_type.fit_transform(df['tur'])
    df['seviye_encoded'] = le_level.fit_transform(df['seviye'])
    
    # Özellikler
    features = ['uzunluk', 'hece_sayisi', 'tur_encoded']
    
    # Hedef
    target = df['seviye_encoded']
    
    X = df[features]
    y = target
    
    # Veriyi böl
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Ölçeklendir
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encoder'ları kaydet
    os.makedirs('models', exist_ok=True)
    joblib.dump(le_level, 'models/le_level.pkl')
    joblib.dump(le_type, 'models/le_type.pkl')
    joblib.dump(le_word, 'models/le_word.pkl')
    
    # Kelime listesini kaydet
    with open('models/words.json', 'w', encoding='utf-8') as f:
        json.dump(df.to_dict('records'), f, ensure_ascii=False)
    
    # Seviye isimlerini kaydet
    level_names = ['A1', 'A2', 'B1', 'B2', 'C1']
    with open('models/levels.json', 'w', encoding='utf-8') as f:
        json.dump(level_names, f, ensure_ascii=False)
    
    return (X_train_scaled, X_test_scaled, y_train, y_test, scaler, features, df, level_names)

def save_model(model, scaler):
    """Modeli kaydeder"""
    joblib.dump(model, 'models/level_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print("✅ Model kaydedildi!")

def create_practice_questions():
    """
    A1'den C1'e kadar İngilizce pratik soruları oluşturur
    Türkçe açıklamalarla birlikte
    """
    
    print("📝 Pratik soruları oluşturuluyor...")
    
    questions = [
        # ============================================
        # A1 SEVİYE SORULAR
        # ============================================
        {
            'type': 'fill_blank',
            'level': 'A1',
            'question': 'I ___ a student.',
            'options': ['am', 'is', 'are', 'be'],
            'correct': 'am',
            'explanation': '"I" ile "am" kullanılır. (Ben bir öğrenciyim.)'
        },
        {
            'type': 'fill_blank',
            'level': 'A1',
            'question': 'She ___ to school every day.',
            'options': ['go', 'goes', 'going', 'went'],
            'correct': 'goes',
            'explanation': '"She" ile "goes" kullanılır. (O her gün okula gider.)'
        },
        {
            'type': 'word_match',
            'level': 'A1',
            'question': '"Apple" kelimesinin Türkçesi nedir?',
            'options': ['Elma', 'Armut', 'Üzüm', 'Muz'],
            'correct': 'Elma',
            'explanation': 'Apple = Elma'
        },
        {
            'type': 'fill_blank',
            'level': 'A1',
            'question': 'They ___ playing football.',
            'options': ['am', 'is', 'are', 'be'],
            'correct': 'are',
            'explanation': '"They" ile "are" kullanılır. (Onlar futbol oynuyor.)'
        },
        {
            'type': 'word_match',
            'level': 'A1',
            'question': '"House" kelimesinin Türkçesi nedir?',
            'options': ['Ev', 'Araba', 'Okul', 'Bahçe'],
            'correct': 'Ev',
            'explanation': 'House = Ev'
        },
        {
            'type': 'fill_blank',
            'level': 'A1',
            'question': 'We ___ happy today.',
            'options': ['am', 'is', 'are', 'be'],
            'correct': 'are',
            'explanation': '"We" ile "are" kullanılır. (Biz bugün mutluyuz.)'
        },
        {
            'type': 'word_match',
            'level': 'A1',
            'question': '"Book" kelimesinin Türkçesi nedir?',
            'options': ['Kitap', 'Defter', 'Kalem', 'Silgi'],
            'correct': 'Kitap',
            'explanation': 'Book = Kitap'
        },
        {
            'type': 'fill_blank',
            'level': 'A1',
            'question': 'I ___ breakfast at 8 am.',
            'options': ['have', 'has', 'had', 'having'],
            'correct': 'have',
            'explanation': '"I" ile "have" kullanılır. (Ben kahvaltıyı sabah 8\'de yaparım.)'
        },
        {
            'type': 'word_match',
            'level': 'A1',
            'question': '"Happy" kelimesinin Türkçesi nedir?',
            'options': ['Mutlu', 'Üzgün', 'Kızgın', 'Şaşkın'],
            'correct': 'Mutlu',
            'explanation': 'Happy = Mutlu'
        },
        {
            'type': 'fill_blank',
            'level': 'A1',
            'question': 'She ___ a doctor.',
            'options': ['am', 'is', 'are', 'be'],
            'correct': 'is',
            'explanation': '"She" ile "is" kullanılır. (O bir doktordur.)'
        },
        {
            'type': 'fill_blank',
            'level': 'A1',
            'question': 'You ___ my friend.',
            'options': ['am', 'is', 'are', 'be'],
            'correct': 'are',
            'explanation': '"You" ile "are" kullanılır. (Sen benim arkadaşımsın.)'
        },
        {
            'type': 'word_match',
            'level': 'A1',
            'question': '"Car" kelimesinin Türkçesi nedir?',
            'options': ['Araba', 'Ev', 'Okul', 'Bahçe'],
            'correct': 'Araba',
            'explanation': 'Car = Araba'
        },
        
        # ============================================
        # A2 SEVİYE SORULAR
        # ============================================
        {
            'type': 'fill_blank',
            'level': 'A2',
            'question': 'I have ___ finished my homework.',
            'options': ['yet', 'already', 'still', 'ever'],
            'correct': 'already',
            'explanation': '"Already" olumlu cümlelerde "zaten" anlamında kullanılır. (Ödevimi zaten bitirdim.)'
        },
        {
            'type': 'fill_blank',
            'level': 'A2',
            'question': 'She is ___ than her sister.',
            'options': ['tall', 'taller', 'tallest', 'more tall'],
            'correct': 'taller',
            'explanation': 'İki kişi karşılaştırılırken "-er" eki kullanılır. (O, kız kardeşinden daha uzundur.)'
        },
        {
            'type': 'word_match',
            'level': 'A2',
            'question': '"Beautiful" kelimesinin Türkçesi nedir?',
            'options': ['Çirkin', 'Güzel', 'Hızlı', 'Yavaş'],
            'correct': 'Güzel',
            'explanation': 'Beautiful = Güzel'
        },
        {
            'type': 'fill_blank',
            'level': 'A2',
            'question': 'They ___ watching TV now.',
            'options': ['am', 'is', 'are', 'be'],
            'correct': 'are',
            'explanation': '"They" ile "are" kullanılır. (Onlar şimdi TV izliyor.)'
        },
        {
            'type': 'word_match',
            'level': 'A2',
            'question': '"Quickly" kelimesinin Türkçesi nedir?',
            'options': ['Hızlıca', 'Yavaşça', 'Dikkatlice', 'Güzelce'],
            'correct': 'Hızlıca',
            'explanation': 'Quickly = Hızlıca'
        },
        {
            'type': 'fill_blank',
            'level': 'A2',
            'question': 'He has ___ lived here for 5 years.',
            'options': ['been', 'be', 'being', 'was'],
            'correct': 'been',
            'explanation': 'Present Perfect\'te "been" kullanılır. (O, 5 yıldır burada yaşıyor.)'
        },
        {
            'type': 'grammar',
            'level': 'A2',
            'question': '"What ___ you doing?"',
            'options': ['am', 'is', 'are', 'be'],
            'correct': 'are',
            'explanation': '"You" ile "are" kullanılır. (Ne yapıyorsun?)'
        },
        {
            'type': 'word_match',
            'level': 'A2',
            'question': '"Interesting" kelimesinin Türkçesi nedir?',
            'options': ['Sıkıcı', 'İlginç', 'Eğlenceli', 'Zor'],
            'correct': 'İlginç',
            'explanation': 'Interesting = İlginç'
        },
        {
            'type': 'fill_blank',
            'level': 'A2',
            'question': 'I ___ to music now.',
            'options': ['listen', 'listens', 'listening', 'listened'],
            'correct': 'listen',
            'explanation': '"I" ile "listen" kullanılır. (Ben şimdi müzik dinliyorum.)'
        },
        {
            'type': 'grammar',
            'level': 'A2',
            'question': '"She ___ to school yesterday."',
            'options': ['go', 'goes', 'went', 'going'],
            'correct': 'went',
            'explanation': 'Geçmiş zaman (yesterday) için "went" kullanılır. (O dün okula gitti.)'
        },
        
        # ============================================
        # B1 SEVİYE SORULAR
        # ============================================
        {
            'type': 'fill_blank',
            'level': 'B1',
            'question': 'If I ___ you, I would accept the offer.',
            'options': ['am', 'was', 'were', 'had been'],
            'correct': 'were',
            'explanation': 'If clause (Type 2) için "were" kullanılır. (Senin yerinde olsam teklifi kabul ederdim.)'
        },
        {
            'type': 'fill_blank',
            'level': 'B1',
            'question': 'She ___ here for five years.',
            'options': ['work', 'works', 'worked', 'has worked'],
            'correct': 'has worked',
            'explanation': 'For + süre ifadesiyle Present Perfect kullanılır. (O, beş yıldır burada çalışıyor.)'
        },
        {
            'type': 'word_match',
            'level': 'B1',
            'question': '"Accumulate" kelimesinin Türkçesi nedir?',
            'options': ['Biriktirmek', 'Harcamak', 'Çalışmak', 'Koşmak'],
            'correct': 'Biriktirmek',
            'explanation': 'Accumulate = Biriktirmek'
        },
        {
            'type': 'grammar',
            'level': 'B1',
            'question': '"I am used to ___ early." hangisi doğru?',
            'options': ['wake up', 'waking up', 'woke up', 'waken up'],
            'correct': 'waking up',
            'explanation': '"Used to" dan sonra V-ing gelir. (Erken kalkmaya alışığım.)'
        },
        {
            'type': 'fill_blank',
            'level': 'B1',
            'question': 'I ___ to the cinema yesterday.',
            'options': ['go', 'went', 'gone', 'going'],
            'correct': 'went',
            'explanation': 'Geçmiş zaman (yesterday) için "went" kullanılır. (Dün sinemaya gittim.)'
        },
        {
            'type': 'word_match',
            'level': 'B1',
            'question': '"Significant" kelimesinin Türkçesi nedir?',
            'options': ['Önemsiz', 'Önemli', 'Büyük', 'Küçük'],
            'correct': 'Önemli',
            'explanation': 'Significant = Önemli'
        },
        {
            'type': 'fill_blank',
            'level': 'B1',
            'question': 'They ___ arrived yet.',
            'options': ['have', 'has', 'had', 'having'],
            'correct': 'have',
            'explanation': '"They" ile "have" kullanılır. (Onlar henüz gelmedi.)'
        },
        {
            'type': 'grammar',
            'level': 'B1',
            'question': '"She is ___ than me." hangisi doğru?',
            'options': ['tall', 'taller', 'tallest', 'more tall'],
            'correct': 'taller',
            'explanation': 'İki kişi karşılaştırılırken "-er" kullanılır. (O benden daha uzun.)'
        },
        
        # ============================================
        # B2 SEVİYE SORULAR
        # ============================================
        {
            'type': 'fill_blank',
            'level': 'B2',
            'question': 'The project was ___ successfully.',
            'options': ['complete', 'completed', 'completing', 'completes'],
            'correct': 'completed',
            'explanation': 'Pasif yapıda V3 kullanılır. (Proje başarıyla tamamlandı.)'
        },
        {
            'type': 'word_match',
            'level': 'B2',
            'question': '"Comprehensive" kelimesinin Türkçesi nedir?',
            'options': ['Kapsamlı', 'Yüzeysel', 'Basit', 'Karmaşık'],
            'correct': 'Kapsamlı',
            'explanation': 'Comprehensive = Kapsamlı'
        },
        {
            'type': 'grammar',
            'level': 'B2',
            'question': 'Had I known, I ___ earlier.',
            'options': ['would come', 'would have come', 'will come', 'came'],
            'correct': 'would have come',
            'explanation': 'Geçmişteki pişmanlık için "would have + V3" kullanılır. (Bilseydim daha erken gelirdim.)'
        },
        {
            'type': 'fill_blank',
            'level': 'B2',
            'question': 'She suggested ___ to the museum.',
            'options': ['go', 'going', 'to go', 'went'],
            'correct': 'going',
            'explanation': '"Suggest" den sonra V-ing kullanılır. (Müzeye gitmeyi önerdi.)'
        },
        {
            'type': 'grammar',
            'level': 'B2',
            'question': '"The book ___ written by a famous author."',
            'options': ['is', 'was', 'were', 'been'],
            'correct': 'was',
            'explanation': 'Pasif yapıda geçmiş zaman için "was" kullanılır. (Kitap ünlü bir yazar tarafından yazıldı.)'
        },
        {
            'type': 'word_match',
            'level': 'B2',
            'question': '"Consequence" kelimesinin Türkçesi nedir?',
            'options': ['Sonuç', 'Sebep', 'Neden', 'Etki'],
            'correct': 'Sonuç',
            'explanation': 'Consequence = Sonuç'
        },
        
        # ============================================
        # C1 SEVİYE SORULAR
        # ============================================
        {
            'type': 'fill_blank',
            'level': 'C1',
            'question': 'The committee ___ reached a unanimous decision.',
            'options': ['has', 'have', 'is', 'are'],
            'correct': 'has',
            'explanation': 'Topluluk isimleri (committee) tekil kabul edilir. (Komite oybirliğiyle karar aldı.)'
        },
        {
            'type': 'grammar',
            'level': 'C1',
            'question': 'By the time we arrive, they ___ the meeting.',
            'options': ['will finish', 'will have finished', 'finish', 'finished'],
            'correct': 'will have finished',
            'explanation': '"By the time" gelecekte tamamlanmışlık bildirir. (Biz vardığımızda onlar toplantıyı bitirmiş olacaklar.)'
        },
        {
            'type': 'word_match',
            'level': 'C1',
            'question': '"Comprehensive" kelimesinin Türkçesi nedir?',
            'options': ['Kapsamlı', 'Yüzeysel', 'Basit', 'Karmaşık'],
            'correct': 'Kapsamlı',
            'explanation': 'Comprehensive = Kapsamlı'
        },
        {
            'type': 'fill_blank',
            'level': 'C1',
            'question': 'He is ___ to be the best candidate.',
            'options': ['considered', 'considering', 'considers', 'consider'],
            'correct': 'considered',
            'explanation': 'Pasif yapıda "considered" kullanılır. (En iyi aday olarak kabul ediliyor.)'
        },
        {
            'type': 'grammar',
            'level': 'C1',
            'question': '"It is imperative that he ___ the report."',
            'options': ['submit', 'submits', 'submitted', 'submitting'],
            'correct': 'submit',
            'explanation': '"Imperative" den sonra subjunctive kullanılır. (Raporu sunması zorunludur.)'
        },
        {
            'type': 'word_match',
            'level': 'C1',
            'question': '"Ambiguous" kelimesinin Türkçesi nedir?',
            'options': ['Belirsiz', 'Açık', 'Net', 'Kesin'],
            'correct': 'Belirsiz',
            'explanation': 'Ambiguous = Belirsiz'
        },
    ]
    
    # JSON olarak kaydet
    os.makedirs('data', exist_ok=True)
    with open('data/practice_questions.json', 'w', encoding='utf-8') as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)
    
    print(f"✅ {len(questions)} pratik sorusu oluşturuldu!")
    
    # Seviye dağılımı
    level_counts = {}
    for q in questions:
        level_counts[q['level']] = level_counts.get(q['level'], 0) + 1
    
    print("   Seviye dağılımı:")
    for level, count in level_counts.items():
        print(f"   {level}: {count} soru")
    
    return questions

if __name__ == "__main__":
    # Kelime verisini oluştur
    df = create_word_data()
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/words.csv', index=False)
    
    # Pratik sorularını oluştur
    create_practice_questions()
    
    print("\n📊 Örnek kelimeler (Türkçe anlamlarıyla):")
    print(df[['kelime', 'turkce', 'tur', 'seviye']].head(10))