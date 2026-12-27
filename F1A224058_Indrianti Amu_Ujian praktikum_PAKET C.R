#A. Data Collection dan Exploratory Data Analysis
#==========================================================
# 1. Membaca dataset dari GitHub
profil <- read.csv("https://raw.githubusercontent.com/irzal/dataset-kuliah/refs/heads/main/profil_belajar_siswa.csv")
nilai <- read.csv("https://raw.githubusercontent.com/irzal/dataset-kuliah/refs/heads/main/nilai_siswa.csv")
advertising <- read.csv("https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Advertising.csv")

# 2. EDA Profil Belajar Siswa
cat("DATA PROFIL BELAJAR SISWA\n")
# Dimensi data
dim(profil)
# Nama variabel
names(profil)
# Tipe data
str(profil)
# Statistik deskriptif
summary(profil)
# Frekuensi variabel kategorik
table(profil$gender)

# 3. EDA Nilai Siswa
cat("DATA NILAI SISWA\n")
dim(nilai)
names(nilai)
str(nilai)
summary(nilai)

# 4. EDA Advertising
cat("DATA ADVERTISING\n")
dim(advertising)
names(advertising)
str(advertising)
summary(advertising)


#B. Data cleaning dan feature engineering
#==========================================================
# 1. Memeriksa kualitas data
cat("Missing Value Profil:\n")
colSums(is.na(profil))

cat("Duplikasi Profil:\n")
sum(duplicated(profil))

cat("Tipe Data Profil:\n")
str(profil)

cat("Missing Value Nilai:\n")
colSums(is.na(nilai))

cat("Duplikasi Nilai:\n")
sum(duplicated(nilai))

cat("Tipe Data Nilai:\n")
str(nilai)

cat("Missing Value Advertising:\n")
colSums(is.na(advertising))

cat("Duplikasi Advertising:\n")
sum(duplicated(advertising))

cat("Tipe Data Advertising:\n")
str(advertising)

# 2. Menangani missing value dan duplikasi
profil <- na.omit(profil)
nilai <- na.omit(nilai)
advertising <- na.omit(advertising)

profil <- profil[!duplicated(profil), ]
nilai <- nilai[!duplicated(nilai), ]
advertising <- advertising[!duplicated(advertising), ]


# 3. Memeriksa nilai yang tidak wajar
summary(profil)
summary(nilai)
summary(advertising)

# Kehadiran harus 0-100 persen
profil <- profil[profil$Kehadiran_Persen >= 0 &
                   profil$Kehadiran_Persen <= 100, ]

# Nilai akademik harus 0-100
kolom_nilai <- c("Rata_Tugas_Smt1",
                 "Rata_UTS_Smt1",
                 "Rata_Akhir_Smt1")

for (kolom in kolom_nilai) {
  profil <- profil[profil[[kolom]] >= 0 &
                     profil[[kolom]] <= 100, ]
}


# 4. Feature Engineering
# Kategori jam belajar
profil$Kategori_Belajar <- cut(
  profil$Jam_Belajar_Per_Minggu,
  breaks = c(-Inf, 5, 10, Inf),
  labels = c("Rendah", "Sedang", "Tinggi")
)

# Kategori kehadiran
profil$Kategori_Kehadiran <- cut(
  profil$Kehadiran_Persen,
  breaks = c(-Inf, 75, 90, Inf),
  labels = c("Rendah", "Sedang", "Tinggi")
)

# 5. Memisahkan NIS dari fitur pemodelan
data_model <- profil[, !names(profil) %in% c("NIS")]

# Menampilkan hasil
head(data_model)

# 6. Persiapan dataset Advertisin
# Memastikan tipe data numerik
advertising$TV <- as.numeric(advertising$TV)
advertising$Radio <- as.numeric(advertising$Radio)
advertising$Newspaper <- as.numeric(advertising$Newspaper)
advertising$Sales <- as.numeric(advertising$Sales)

# Menampilkan dataset siap pemodelan
str(advertising)
summary(advertising)
colSums(is.na(advertising))

# Menyimpan data hasil cleaning
write.csv(profil, "profil_belajar_clean.csv", row.names = FALSE)
write.csv(nilai, "nilai_siswa_clean.csv", row.names = FALSE)
write.csv(advertising, "advertising_clean.csv", row.names = FALSE)


#C. Supervised learning
#==========================================================
# 1. Memanggil library
library(caret)
library(rpart)

# 2. Membaca dataset
profil <- read.csv("https://raw.githubusercontent.com/irzal/dataset-kuliah/refs/heads/main/profil_belajar_siswa.csv")
advertising <- read.csv("https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Advertising.csv")

# 3. Persiapan data klasifikasi
profil <- na.omit(profil)
profil <- profil[!duplicated(profil), ]
profil$Status_Smt2 <- as.factor(profil$Status_Smt2)
# Menghapus NIS dan target dari fitur
data_model <- profil[, !names(profil) %in% c("NIS")]

# 4. Membagi data training dan testing (80:20)
set.seed(123)
indeks <- createDataPartition(
  data_model$Status_Smt2,
  p = 0.8,
  list = FALSE
)
train <- data_model[indeks, ]
test <- data_model[-indeks, ]

# 5. Membangun model klasifikasi Decision Tree
model_klasifikasi <- rpart(
  Status_Smt2 ~ .,
  data = train,
  method = "class"
)

# 6. Prediksi data testing
prediksi <- predict(model_klasifikasi, test, type = "class")

# 7. Confusion Matrix
cm <- confusionMatrix(prediksi, test$Status_Smt2)
print(cm$table)

# 8. Menghitung metrik evaluasi
accuracy <- cm$overall["Accuracy"]
kelas_positif <- levels(test$Status_Smt2)[2]
precision <- cm$byClass["Precision"]
recall <- cm$byClass["Recall"]
f1 <- cm$byClass["F1"]
cat("\nAccuracy:", accuracy)
cat("\nPrecision:", precision)
cat("\nRecall:", recall)
cat("\nF1-Score:", f1)

# 9. REGRESI DATA ADVERTISING
advertising <- na.omit(advertising)
advertising <- advertising[!duplicated(advertising), ]
# Menghapus kolom indeks jika tersedia
advertising <- advertising[, !names(advertising) %in% "X"]
# Membagi data training dan testing (80:20)
set.seed(123)
indeks_regresi <- sample(
  1:nrow(advertising),
  size = 0.8 * nrow(advertising)
)
train_reg <- advertising[indeks_regresi, ]
test_reg <- advertising[-indeks_regresi, ]

# 10. Membangun model regresi
model_regresi <- lm(
  Sales ~ TV + Radio + Newspaper,
  data = train_reg
)

# 11. Prediksi data testing
prediksi_reg <- predict(model_regresi, test_reg)
aktual <- test_reg$Sales

# 12. Evaluasi model regresi
MAE <- mean(abs(aktual - prediksi_reg))
RMSE <- sqrt(mean((aktual - prediksi_reg)^2))
R_squared <- 1 - sum((aktual - prediksi_reg)^2) /
  sum((aktual - mean(aktual))^2)
cat("\nMAE:", MAE)
cat("\nRMSE:", RMSE)
cat("\nR-Squared:", R_squared)

#D. Unsupervised learning dan perbandingan
#==========================================================
# 1. Membaca dataset
profil <- read.csv("https://raw.githubusercontent.com/irzal/dataset-kuliah/refs/heads/main/profil_belajar_siswa.csv")

# 2. Memilih variabel numerik
data_cluster <- profil[, sapply(profil, is.numeric)]

# Menghapus NIS jika tersedia
data_cluster <- data_cluster[, !names(data_cluster) %in% "NIS"]

# 3. Membersihkan data
data_cluster <- na.omit(data_cluster)

# 4. Standarisasi data
data_scaled <- scale(data_cluster)

# 5. Membentuk model K-Means
set.seed(123)

model_kmeans <- kmeans(
  data_scaled,
  centers = 3,
  nstart = 25
)

# 6. Hasil pengelompokan
print(model_kmeans)

# 7. Menambahkan hasil cluster
data_cluster$Cluster <- model_kmeans$cluster

# 8. Menampilkan jumlah anggota cluster
table(data_cluster$Cluster)

# 9. Menampilkan rata-rata setiap cluster
aggregate(
  data_cluster[, -ncol(data_cluster)],
  by = list(Cluster = data_cluster$Cluster),
  FUN = mean
)

#E. Validasi eksekusi dan ekspor
#==========================================================
# 1. Membuat folder hasil
dir.create("D:/TP DATA SAINS/hasil", showWarnings = FALSE)

# 2. Ekspor dataset hasil cleaning dan feature engineering
write.csv(profil, "D:/TP DATA SAINS/hasil/profil_clean.csv",
          row.names = FALSE)
write.csv(nilai, "D:/TP DATA SAINS/hasil/nilai_clean.csv",
          row.names = FALSE)
write.csv(advertising, "D:/TP DATA SAINS/hasil/advertising_clean.csv",
          row.names = FALSE)

# 3. Ekspor hasil clustering
write.csv(data_cluster, "D:/TP DATA SAINS/hasil/hasil_clustering.csv",
          row.names = FALSE)

# 4. Ekspor hasil prediksi klasifikasi
hasil_klasifikasi <- data.frame(
  Aktual = test$Status_Smt2,
  Prediksi = prediksi
)
write.csv(hasil_klasifikasi,
          "D:/TP DATA SAINS/hasil/prediksi_klasifikasi.csv",
          row.names = FALSE)

# 5. Ekspor metrik regresi
metrik_regresi <- data.frame(
  MAE = MAE,
  RMSE = RMSE,
  R_squared = R_squared
)
write.csv(metrik_regresi,
          "D:/TP DATA SAINS/hasil/metrik_regresi.csv",
          row.names = FALSE)

# 6. Visualisasi hasil clustering
png("D:/TP DATA SAINS/hasil/grafik_clustering.png",
    width = 800, height = 600)
plot(data_scaled[, 1], data_scaled[, 2],
     col = model_kmeans$cluster,
     pch = 19,
     main = "Hasil Clustering K-Means",
     xlab = "Variabel 1",
     ylab = "Variabel 2")
dev.off()

# 7. Visualisasi hasil regresi
png("D:/TP DATA SAINS/hasil/grafik_regresi.png",
    width = 800, height = 600)
plot(aktual, prediksi_reg,
     main = "Aktual vs Prediksi Sales",
     xlab = "Sales Aktual",
     ylab = "Sales Prediksi",
     pch = 19,
     col = "blue")
abline(0, 1, col = "red")
dev.off()

# 8. Validasi hasil ekspor
list.files("D:/TP DATA SAINS/hasil")
cat("Seluruh hasil berhasil disimpan.")

#INDRIANTI AMU_F1A224058_UJIAN PRAKTIKUM PENGANTAR SAINS DATA_TANGGAL 27 DESEMBER 2026
#BERTEMPAT DI UNIVERSITAS HALU OLEO_FAKULTAS MATEMATIKA DAN ILMU PEGETAHUAN ALAM_JURUSAN MATEMATIKA_PROGRAM STUDI S1 STATISTIKA_ANGKATAN 2024
#KESIBUKAN SAAT INI KKULIAH DAN MENCOBA AKTIF DI OGRANISASI EKSTERNAL MAUPUN INTERNAL SEPERTI HMI KOMESARIAT FISIP CABANG KENDARI DAN PAGUYUBAN TONGKUNO RAYA
