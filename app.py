import streamlit as st
import numpy as np
import streamlit as st
import parselmouth
import pandas as pd

clean = pd.read_csv(clean.csv)

def compare(script_id, dur, f0, db):
    if "session_dir" not in st.session_state:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        script_name = os.path.splitext(script_id)[0]
        dir_path = os.path.join(base_dir, f"{script_name}_{timestamp}")
        os.makedirs(dir_path, exist_ok=True)
        st.serrion_state.session_dir = dir_path
    session_dir = st.session_state.session_dir

    st.write("練習開始")
    if "take_num" not in st.session_state:
        st.session_state.take_num = 1

    st.write(f"【Take {st.session_state.take_num}】")
    audio_value = st.audio_input("マイクを押して録音開始")
    if audio_value is not None:
        st.audio(audio_value)
        col1,col2 = st.colmuns(2)
        with col1:
            if st.button("このテイクで評価へ"):
                take_filname = os.path.join(session_dir, f"take{st.session_state.take_num}.wav")
                with open(take_filname,"wb") as f:
                    f.write(audio_value.getbuffer())
                sound = parselmouth.Sound(take_filname)
                duration = sound.get_total_duration()
                pitch = sound.to_pitch()
                nonzero_pitch = pitch.selected_array["frequency"][pitch.sound_array["frequency"]>0]
                f0_range = (np.percentile(nonzero_pitch, 95)-np.percentile(nonzero_pitch,5))
                intensity = sound.to_intensity()
                valid_intensity = intensity.values[0][intensity.values[0]>0]
                mean_intensity = float(valid_intensity.mean()) if len(valid_intensity)>0 else >0
                st.write("判定結果")
                compare(
                    script_id=script_id,
                    user_dur=duration,
                    user_f0=f0_range,
                    user_db=mean_intensity,
                    stats_df=clean
                    )
        with col2:
            if st.button("もう一度"):
                st.session_state.take_num += 1
                st.rerun()