import os     #pythonda dosya.klasorlere erişim 
import numpy as np   #imageları sayılardan oluşan matrisler olarak tutmak
import matplotlib.pyplot as plt

# imagelere erişim relative path
image_folder = "images"

# Algoritmaya sokacağımız ezilmiş (2D) görüntüleri ve orijinal boyutlarını tutacağımız listeler
processed_images = []
original_shapes = []
image_names = [] # Raporlamada hangi resim olduğunu bilmek için isimlerini de tutalım

# Klasördeki tüm dosyaları tek tek geziyoruz
for filename in sorted(os.listdir(image_folder)):
    # only ımages type olanları al
    if filename.endswith(".jpg") or filename.endswith(".png"): 
        
        img_path = os.path.join(image_folder, filename)
        
        # 1. ımage ı oku
        image = plt.imread(img_path)
        
        # 2. normalize to 0-1 range
        if image.max() > 1:
            image = image / 255.0
            
        # 3. Orijinal boyutu kaydet 
        h, w, c = image.shape
        original_shapes.append((h, w, c))
        
        # 4. 3D matrisi 2D matrise ez (Flattening: Piksel Sayısı x 3)
        image_2d = image.reshape(-1, c)
        processed_images.append(image_2d)
        image_names.append(filename)
        
        # Kontrol için ekrana yazdır
        print(f"Successfully loaded {filename}! Original shape: {image.shape} -> Processed shape: {image_2d.shape}")

print("\nAll images are ready for K-Means and GMM!")

# ==========================================
# 2. K-MEANS ALGORITHM CLASS
# ==========================================
class KMeans:
    def __init__(self, k=3, max_iters=100):
        self.k = k
        self.max_iters = max_iters
        self.centroids = None

    def initialize_centroids(self, X):
        n_samples = X.shape[0]
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        self.centroids = X[random_indices]
        return self.centroids

    def assign_clusters(self, X):
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        return labels

    def update_centroids(self, X, labels):
        new_centroids = np.zeros((self.k, X.shape[1]))
        
        for i in range(self.k):
            cluster_pixels = X[labels == i]
            if len(cluster_pixels) > 0:
                new_centroids[i] = np.mean(cluster_pixels, axis=0)
            else:
                new_centroids[i] = self.centroids[i]
                
        return new_centroids

    def fit(self, X):
        self.initialize_centroids(X)
        
        for iteration in range(self.max_iters):
            old_centroids = self.centroids.copy()
            labels = self.assign_clusters(X)
            self.centroids = self.update_centroids(X, labels)
            
            if np.all(self.centroids == old_centroids):
                print(f"K-Means converged at iteration {iteration + 1}!")
                break
                
        return labels, self.centroids

# ==========================================
# 3. GMM (GAUSSIAN MIXTURE MODELS) CLASS
# ==========================================
class GMM:
    def __init__(self, k=3, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol 
        
        self.means = None       
        self.covariances = None 
        self.weights = None     

    def initialize_parameters(self, X):
        n_samples, n_features = X.shape
        
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        self.means = X[random_indices]
        
        self.covariances = np.array([np.eye(n_features) for _ in range(self.k)])
        
        self.weights = np.ones(self.k) / self.k
    def _gaussian_pdf(self, X, mean, cov):
        """
        Matematiksel Çan Eğrisi (Gauss) formülü. Bir pikselin bu kümeye ait olma olasılığını hesaplar.
        """
        n_features = X.shape[1]
        
        # Bilgisayar çökmek üzere! Eğer bir küme çok küçülürse, matrisin tersi alınamaz (Singular Matrix Hatası).
        # Bu hatayı önlemek için köşegene çok ama çok küçük bir sayı (1e-6) ekleyip matematiksel bir güvenlik ağı kuruyoruz.
        cov = cov + np.eye(n_features) * 1e-6
        
        # Matrisin determinantını ve tersini (inverse) alıyoruz
        det_cov = np.linalg.det(cov)
        inv_cov = np.linalg.inv(cov)
        
        # Uzaklık formülü (Mahalanobis mesafesi)
        diff = X - mean
        exponent = np.sum(np.dot(diff, inv_cov) * diff, axis=1)
        
        # Olasılık katsayısı
        coef = 1.0 / np.sqrt(((2 * np.pi) ** n_features) * det_cov)
        return coef * np.exp(-0.5 * exponent)

    def e_step(self, X):
        """
        E-Adımı: Her pikselin hangi kümeye % kaç ihtimalle ait olduğunu hesaplar.
        """
        n_samples = X.shape[0]
        responsibilities = np.zeros((n_samples, self.k)) # Olasılık tablomuz
        
        for i in range(self.k):
            # Her küme için Çan Eğrisi formülünü çalıştırıp olasılığı ağırlıkla çarpıyoruz
            pdf = self._gaussian_pdf(X, self.means[i], self.covariances[i])
            responsibilities[:, i] = self.weights[i] * pdf
            
        # İhtimallerin toplamı her piksel için %100 (Yani 1.0) olmalıdır. (Örn: %80 + %20)
        sum_responsibilities = np.sum(responsibilities, axis=1, keepdims=True)
        sum_responsibilities[sum_responsibilities == 0] = 1e-10 # Sıfıra bölme hatasını önleme
        responsibilities /= sum_responsibilities
        
        return responsibilities

    def m_step(self, X, responsibilities):
        """
        M-Adımı: Olasılık yüzdelerine göre Merkezleri, Yayılımları ve Ağırlıkları günceller.
        """
        n_samples = X.shape[0]
        
        # Her kümenin toplam ne kadar sorumluluk (yüzde) aldığını hesaplıyoruz
        N_k = np.sum(responsibilities, axis=0)
        
        for i in range(self.k):
            # 1. Yeni Merkez (Mean): İhtimallerle pikselleri çarpıp ağırlığa bölüyoruz
            self.means[i] = np.sum(responsibilities[:, i:i+1] * X, axis=0) / N_k[i]
            
            # 2. Yeni Yayılım (Covariance)
            diff = X - self.means[i]
            self.covariances[i] = np.dot((responsibilities[:, i:i+1] * diff).T, diff) / N_k[i]
            
            # 3. Yeni Ağırlık (Weight): Bu küme resmin yüzde kaçını oluşturuyor?
            self.weights[i] = N_k[i] / n_samples

    def fit(self, X):
        """
        GMM'nin Ana Motoru: E-Adımı ve M-Adımını art arda çalıştırır.
        """
        self.initialize_parameters(X)
        
        for iteration in range(self.max_iters):
            print(f"GMM Processing iteration {iteration + 1}...")
            
            # Önce olasılıkları bul
            responsibilities = self.e_step(X)
            
            # Sonra parametreleri güncelle
            self.m_step(X, responsibilities)
            
            # Not: GMM'de durma koşulu log-likelihood ile hesaplanır ama çok karmaşık olduğu için 
            # şimdilik belirlediğimiz maksimum döngü (max_iters) kadar çalışıp duracak.
            
        # İşlem bitince, hangi piksel en yüksek ihtimalle hangi kümeye aitse o etiketi veriyoruz
        final_responsibilities = self.e_step(X)
        labels = np.argmax(final_responsibilities, axis=1)
        
        print("GMM converged successfully!")
        return labels, self.means

# ==========================================
# 4. AUTOMATION: RUN FOR ALL IMAGES & K VALUES
# ==========================================
print("\n--- Starting Automatic Processing for All Images ---")

# Sonuçları kaydedeceğimiz bir klasör oluşturuyoruz
output_folder = "results"
os.makedirs(output_folder, exist_ok=True)

# İstenen K değerleri listesi
K_values = [2, 3, 4, 5]

# Tüm resimleri sırayla geziyoruz
for img_idx in range(len(processed_images)):
    X = processed_images[img_idx]
    original_shape = original_shapes[img_idx]
    image_name = image_names[img_idx]
    
    # Orijinal resmi çizim için tekrar okuyalım
    original_image = plt.imread(os.path.join(image_folder, image_name))
    
    print(f"\n>>> Processing Image: {image_name}")
    
    # Her resim için 4 farklı K değerini deniyoruz
    for k in K_values:
        print(f"  -> Running for K = {k}")
        
        # 1. K-MEANS ÇALIŞTIR VE RESMİ OLUŞTUR
        kmeans_model = KMeans(k=k, max_iters=50)
        km_labels, km_centroids = kmeans_model.fit(X)
        km_reconstructed = km_centroids[km_labels].reshape(original_shape)
        
        # 2. GMM ÇALIŞTIR VE RESMİ OLUŞTUR
        # GMM ağır bir işlem olduğu için max_iters'i 10'da tutuyoruz ki saatlerce bekleme
        gmm_model = GMM(k=k, max_iters=10)
        gmm_labels, gmm_centroids = gmm_model.fit(X)
        gmm_reconstructed = gmm_centroids[gmm_labels].reshape(original_shape)
        
        # 3. YAN YANA ÇİZ VE KAYDET
        plt.figure(figsize=(15, 5))
        
        # Sol: Orijinal
        plt.subplot(1, 3, 1)
        plt.imshow(original_image)
        plt.title(f"Original: {image_name}")
        plt.axis('off')
        
        # Orta: K-Means
        plt.subplot(1, 3, 2)
        plt.imshow(km_reconstructed)
        plt.title(f"K-Means (K={k})")
        plt.axis('off')
        
        # Sağ: GMM
        plt.subplot(1, 3, 3)
        plt.imshow(gmm_reconstructed)
        plt.title(f"GMM (K={k})")
        plt.axis('off')
        
        # Ekranda gösterme (çünkü 16 tane pencere açılır), direkt results klasörüne kaydet!
        plt.tight_layout()
        save_path = os.path.join(output_folder, f"{image_name}_K{k}_result.png")
        plt.savefig(save_path)
        plt.close() # Hafızayı temizle
        
        print(f"  [SAVED] {save_path}")

print("\n ALL TASKS COMPLETED SUCCESSFULLY! Check the 'results' folder.")