import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from streamlit_option_menu import option_menu
from PIL import Image
from ultralytics import YOLO
import time

def visualization(diameter,berat,kadar_gula):
    fig= plt.figure()
    plt.title('diameter vs kadar gula vs tebal kulit')
    ax = fig.add_subplot(projection='3d')
    ax.scatter(diameter,berat,kadar_gula)
    plt.show()

def kematangan():
    st.info('Anda bisa melakukan prediksi tingkat kematangan sawit dengan memasukan data berikut')
    col1,col2 = st.columns(2)
    with col1:
        KeDiameter_sawit = st.slider('Diameter',0.0,15.0,8.0)
        keBerat_sawit = st.slider('Berat',0.0,30.0,23.0)
        keTebal_Kulit_sawit = st.slider('Tebal Kulit',0.0,5.0,0.5)
        keKadarGula = st.slider('Kadar Gula',0.0,18.0,12.0)
    with col2:
        keMusim_panen = st.pills('Musim Panen',['hujan','kemarau'],default='kemarau')
        keWarna_sawit = st.pills('Warna',['ungu','merah','coklat'],default='ungu')
        df = pd.DataFrame([[KeDiameter_sawit,keBerat_sawit,keKadarGula,keTebal_Kulit_sawit,keWarna_sawit,keMusim_panen,]],columns=['diameter','berat','kadar_gula','tebal_kulit','warna','musim_panen'])
        keModel = joblib.load('jkot_kematangan.joblib')
    if st.button('prediksi'):
        prediksi = keModel.predict(df)
        print(df)
        prediksi = keModel.predict(df)
        persentase = max(keModel.predict_proba(df)[0])*100            
        st.success(f'Tingkat Kematangan : {prediksi[0]}')
        st.success(f'presentase {persentase:.2f} %')
        visualization(KeDiameter_sawit,keBerat_sawit,keKadarGula)
          
def sawit_detec():
    if 'uploaded_image' not in st.session_state:
        st.session_state.uploaded_image = None
    if 'uploaded_key' not in st.session_state:
        st.session_state.uploaded_key = 0
        
    file = st.file_uploader(label='Foto Sawit',type=['png','jpg','jpeg'],key=f'uploader_{st.session_state.uploaded_key}')
    if file is not None:
        st.session_state.uploaded_image = Image.open(file)
        print(st.session_state.uploaded_image)
    if st.session_state.uploaded_image is not None:
        st.image(st.session_state.uploaded_image,caption='')
        if st.button('❌ Hapus & Upload Ulang'):
            st.session_state.uploaded_key += 1
            st.session_state.uploaded_image =  None 
            st.rerun() 
        
        if st.button('Deteksi Sawit'):
            pt = 'Sabar Bang!'
            mybar = st.progress(0,text=pt)
            for  i in range(100):
                time.sleep(0.01)
                mybar.progress(i+1,text=pt)
                model = YOLO('best.pt')
                results = model.predict(source=st.session_state.uploaded_image, conf=0.25)
                res_ploted = results[0].plot()
                res_ploted = res_ploted[:, :, ::-1]
            st.image(res_ploted,caption='Hasil Deteksi',use_container_width=True)
            text = ''
            if len(results[0].boxes) > 0:
                        st.success('Sawit Terdeteksi')
            else:
                        st.error('Sawit tidak terdeteksi')
    else:
        st.warning('upload foto sawit anda terlebih dahulu')
    

    
def kualitas():
    st.info('Anda bisa melakukan prediksi kualitas sawit dengan memasukan data berikut')
    col1,col2 = st.columns(2)
    with col1:
        kuDiamter_sawit = st.slider('Diameter',0.0,15.0,8.0)
        kuBerat_sawit = st.slider('Berat',0.0,30.0,23.0)
        kuTebal_kulit_sawit = st.slider('Tebal Kulit',0.0,5.0,0.5)
        kuKadar_gula_sawit = st.slider('Kadar Gula',0.0,18.0,12.0)
    with col2:
        kuMusim_panen = st.pills('Musim Panen',['hujan','kemarau'],default='hujan')
        kuWarna_sawit = st.pills('Warna',['ungu','merah','coklat'],default='ungu')
        df = pd.DataFrame([[kuDiamter_sawit,kuBerat_sawit,kuKadar_gula_sawit,kuTebal_kulit_sawit,kuWarna_sawit,kuMusim_panen]],columns=['diameter','berat','kadar_gula','tebal_kulit','warna','musim_panen'])
    if st.button('prediksi'):
        model = joblib.load('jkot_kualitas.sawit.joblib')
        prediksi = model.predict(df)
        presentase = max(model.predict_proba(df)[0])*100
        st.success(f'Kualitas : {prediksi[0]}')
        st.success(f'persentase : {presentase:.2f} %')
        visualization(kuDiamter_sawit,kuBerat_sawit,kuKadar_gula_sawit)
        



def main():
    st.title('🌴 SENYAWIT PREDICTION')
    with st.sidebar:
        opt = option_menu(
            'Menu',['Prediksi Kualitas','Prediksi Kematangan','Deteksi Sawit'],icons=['tree','book','camera']
        )
    
    if opt == 'Prediksi Kualitas':
        kualitas()
    elif opt == 'Prediksi Kematangan':
        kematangan()
    elif opt == 'Deteksi Sawit':
        sawit_detec() 
if __name__ == '__main__':
    main()