Berikut adalah aplikasi untuk melakukan prediksi tingkat kematangan sawit berdasarkan beberapa inputan data, dan akan di visualisasikan melalui panel di aplikasi berbasis python dengan kerangka kerja
streamlit.
berharap aplikasi ini dapat membantu seorang petani dan pengelola kebun sawit untuk melakukan prediksi tingkat kematangan dan kualitas buah sawit sedini munkgin untuk emngurangi resiko
adanya gagal panen , yang dikarenakan faktor tertentu. 
saya merancang aplikasi tersebut sedimikian rupa agar dapat dipahami dengan baik oleh pengguna awam.

cara penggunaan:
1.Halaman aplikasi utama terletak pada file app.py , anda perlu menginstall beberapa pustaka , berikut daftar pustaka yang perlu anda install
-Streamlit
-joblib
-sklearn
-numpy
-pandas
-yolo
2.ada 2 model yang saya telah sediakan , yaitu model untuk memprediksi kematangan dan kualitas dengan ekstensi file.joblib
3.file best.pt dan last.pt adalah model hasil training menggunakan yolo untuk mendeteksi eksistensi buah sawit yang telah di panen

