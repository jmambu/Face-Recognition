# 🧠 Face Recognition Male/Female Classification

<h2 align="center">🔥 <b>BUSINESS PROBLEM</b> 🔥</h2>

## 🚀 Meningkatkan pengalaman belanja online melalui deteksi gender otomatis berbasis citra wajah.

---

## 🌟 Overview

Pada **e-commerce modern** sesi registrasi data diri menjadi pengalaman pertama pengguna terhadap ecommerce yang dikunjungi.  
Sesi aawal ini merupakan sebagai bentuk awal **personalisasi rekomendasi produk**, **analisis demografi pelanggan**, serta akan menghadirkan pengalaman belanja yang lebih relevan dan efisien.

---

## 🎯 Problem

- Pengguna sering melakukan skip/ignore registrasi.
- Saat registrasi yang memiliki step terlalu banyak **membutuhkan waktu yang panjang**
- Sistem kehilangan potensi untuk **menganalisis demografi dan perilaku pengguna** secara real-time.

---

## 💡 Objective

- Menggunakan teknologi **Face Recognition** untuk mendeteksi gender secara otomatis.

---

## 📊 Dataset

- 5000 images sampling dari Celeb dataset link: https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html

## ⚙️ Model Architecture

Model dikembangkan dengan menggunakan **ResNet18 (pretrained)** dari `torchvision.models`, kemudian dilakukan fine-tuning dengan penambahan layer baru agar sesuai dengan kebutuhan klasifikasi gender.

```python
# --- Model setup ---
self.model = models.resnet18(pretrained=True)
num_ftrs = self.model.fc.in_features
self.model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_ftrs, 256),
    nn.ReLU(),
    nn.Linear(256, num_classes)
)
self.model = self.model.to(self.device)
```

Untuk detail dari train, temuan, code, dan dokumentasi teknisi pada file: https://github.com/MuhArifBudiman/Face-Recognition/blob/main/resnet_training.ipynb

---

# 🧠 Training Configuration

| **Parameter** | **Value**        |
| ------------- | ---------------- |
| Optimizer     | Adam             |
| Learning Rate | 1e-6             |
| Loss Function | CrossEntropyLoss |
| Batch Size    | 32               |
| Epochs        | 100              |

---

# 🚀 Future Improvements

- Penambahan fitur pengenalan usia dan ekspresi wajah.
- Integrasi dengan sistem rekomendasi produk e-commerce.
- Penggunaan dataset yang lebih beragam secara budaya berpakaian.

---

# 👤 Author

Muhammad Arif Budiman
📧 [m.arifbudiman217@gmail.com]
🔗 [https://www.linkedin.com/in/m-arifbudiman21/]

# Additional 
Informasi mengenai project ini juga tersedia di Power Point berikut: https://github.com/MuhArifBudiman/Face-Recognition/blob/main/Face%20recognition.pptx
<h2 align="center"> <b>Proyek ini dibuat untuk eksplorasi pembelajaran Computer Vision dan penerapan business problemnya. Terinspirasi dari registrasi awal ecommerce untuk menghadirkan pengalaman belanja yang lebih personal.</b> </h2>
